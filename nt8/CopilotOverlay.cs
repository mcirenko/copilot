/*
 * CopilotOverlay.cs — NinjaTrader 8 Live Alert Chart Overlay (Phase 6.2 — Pillar 1)
 * =================================================================================
 *
 * Fixes & Improvements:
 * * Handles Python's spaced JSON (`"type": "status"`) so Replay start/stop
 *   clears old overlays cleanly, while same-day NT8 reconnects preserve active
 *   drawings.
 * * Supports `session_sync` on `/ws/ui` connect so reloading or switching a
 *   chart immediately re-draws all currently OPEN alerts.
 * * Plots `TP1 (+1.0R)` dashed horizontal line on trend shorts (`short_ema9_pb_1s`,
 *   `short_fb_stop1.0`) and updates to `[TP1 HIT -> BE]` on touch.
 * * Displays amber `MAGNET @ ...` warning and `[PRE-OPEN SCALP]` tags in the
 *   top-right active alert banner alongside advisory `[CUT? 3m]`.
 * * Logs every drawn, skipped (SHADOW / A+ filter), or resolved alert to the
 *   NinjaScript Output window for instant verification across all specialists.
 */

#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Globalization;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Media;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Tools;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

namespace NinjaTrader.NinjaScript.Indicators
{
    public class CopilotOverlay : Indicator
    {
        private class OverlayAlert
        {
            public int Id;
            public string Specialist;
            public string Side;
            public string Tier;
            public string Grade;
            public string Status;
            public string TimeEt;
            public double EntryPx;
            public double StopPx;
            public double Tp1Px;
            public double TgtPx;
            public string ExitMode;
            public double TrailPx;
            public double PctRank;
            public double NetR;
            public bool EarlyCutWarn;
            public bool Tp1Hit;
            public string RunnerStatus;
            public bool PreOpenScalp;
            public string MagnetText;
            public string SizingLabel;
        }

        private bool _isNqChart;
        private CancellationTokenSource _cts;
        private Task _wsTask;

        private readonly object _alertLock = new object();
        private readonly Dictionary<int, OverlayAlert> _activeAlerts = new Dictionary<int, OverlayAlert>();
        private readonly HashSet<string> _drawnTags = new HashSet<string>();

        [NinjaScriptProperty]
        [Display(Name = "UI WebSocket URL", Description = "Feruza dashboard WebSocket endpoint", Order = 1, GroupName = "Copilot Overlay")]
        public string UiServerUrl { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show SHADOW Alerts", Description = "Plot paper-observe SHADOW tier alerts", Order = 2, GroupName = "Copilot Overlay")]
        public bool ShowShadowAlerts { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "A+ Signals Only", Description = "Only plot A+ (>= p85) alerts on chart", Order = 3, GroupName = "Copilot Overlay")]
        public bool ShowOnlyAPlus { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show Top-Right Banner", Description = "Display compact active alert summary in top-right", Order = 4, GroupName = "Copilot Overlay")]
        public bool ShowBanner { get; set; }

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "Draws Feruza Entry / SL / TP lines on NQ and MNQ charts via /ws/ui.";
                Name = "CopilotOverlay";
                Calculate = Calculate.OnBarClose;
                IsOverlay = true;
                IsSuspendedWhileInactive = false;
                BarsRequiredToPlot = 1;

                UiServerUrl = "ws://127.0.0.1:8000/ws/ui";
                ShowShadowAlerts = false;
                ShowOnlyAPlus = false;
                ShowBanner = true;
            }
            else if (State == State.DataLoaded)
            {
                string master = Instrument != null && Instrument.MasterInstrument != null
                    ? Instrument.MasterInstrument.Name.ToUpperInvariant()
                    : "";
                _isNqChart = (master == "NQ" || master == "MNQ");

                if (_isNqChart)
                {
                    _cts = new CancellationTokenSource();
                    _wsTask = Task.Run(() => WebSocketReceiveLoopAsync(_cts.Token));
                }
            }
            else if (State == State.Terminated)
            {
                try
                {
                    _cts?.Cancel();
                    _wsTask?.Wait(1000);
                }
                catch { }
                finally
                {
                    _cts?.Dispose();
                }
            }
        }

        protected override void OnBarUpdate()
        {
            if (!_isNqChart || State != State.Realtime)
                return;

            bool hasActive;
            lock (_alertLock)
                hasActive = _activeAlerts.Count > 0;

            if (hasActive)
                RedrawAllOverlays();
        }

        private async Task WebSocketReceiveLoopAsync(CancellationToken token)
        {
            byte[] buf = new byte[8192];

            while (!token.IsCancellationRequested)
            {
                using (var ws = new ClientWebSocket())
                {
                    try
                    {
                        ws.Options.KeepAliveInterval = TimeSpan.FromSeconds(15);
                        await ws.ConnectAsync(new Uri(UiServerUrl), token).ConfigureAwait(false);
                        Print("CopilotOverlay: Connected to " + UiServerUrl);

                        while (ws.State == WebSocketState.Open && !token.IsCancellationRequested)
                        {
                            using (var ms = new MemoryStream())
                            {
                                WebSocketReceiveResult res;
                                do
                                {
                                    res = await ws.ReceiveAsync(new ArraySegment<byte>(buf), token).ConfigureAwait(false);
                                    if (res.MessageType == WebSocketMessageType.Close)
                                        break;
                                    ms.Write(buf, 0, res.Count);
                                }
                                while (!res.EndOfMessage);

                                if (res.MessageType == WebSocketMessageType.Close)
                                    break;

                                string json = Encoding.UTF8.GetString(ms.ToArray());
                                ProcessServerMessage(json);
                            }
                        }
                    }
                    catch (OperationCanceledException)
                    {
                        if (token.IsCancellationRequested) break;
                    }
                    catch (Exception ex)
                    {
                        Print("CopilotOverlay: Reconnecting in 3s (" + ex.Message + ")");
                    }

                    if (!token.IsCancellationRequested)
                    {
                        try { await Task.Delay(3000, token).ConfigureAwait(false); }
                        catch (OperationCanceledException) { break; }
                    }
                }
            }
        }

        private void ProcessServerMessage(string json)
        {
            if (string.IsNullOrEmpty(json))
                return;

            string msgType = ExtractString(json, "type", "");

            // Clear chart lines on Replay start/stop (matches Python's spaced JSON)
            if (msgType == "status" && (json.Contains("Replaying ") || json.Contains("Replay stopped")))
            {
                bool hadAny;
                lock (_alertLock)
                {
                    hadAny = _activeAlerts.Count > 0;
                    _activeAlerts.Clear();
                }
                if (hadAny)
                    ScheduleRedraw();
                return;
            }

            if (msgType != "bar_update" && msgType != "alert_updates_only" && msgType != "session_sync")
                return;

            if (!json.Contains("\"alerts\"") && !json.Contains("\"alert_updates\""))
                return;

            var parsed = new List<OverlayAlert>();
            ExtractAlertsFromArray(json, "alerts", parsed);
            ExtractAlertsFromArray(json, "alert_updates", parsed);

            if (parsed.Count == 0)
                return;

            bool changed = false;
            lock (_alertLock)
            {
                foreach (var a in parsed)
                {
                    if (a.Id <= 0) continue;

                    if (a.Status != "OPEN")
                    {
                        if (_activeAlerts.Remove(a.Id))
                        {
                            Print(string.Format(CultureInfo.InvariantCulture,
                                "CopilotOverlay: Cleared #{0} ({1}) -> {2} ({3:+0.00;-0.00;0.00}R)",
                                a.Id, a.Specialist, a.Status, a.NetR));
                            changed = true;
                        }
                        continue;
                    }

                    if (!ShowShadowAlerts && a.Tier == "SHADOW")
                    {
                        if (msgType != "alert_updates_only")
                            Print(string.Format(CultureInfo.InvariantCulture,
                                "CopilotOverlay: Skipped #{0} ({1}) — SHADOW tier (enable ShowShadowAlerts to plot)",
                                a.Id, a.Specialist));
                        continue;
                    }
                    if (ShowOnlyAPlus && a.Grade != "A+")
                    {
                        if (msgType != "alert_updates_only")
                            Print(string.Format(CultureInfo.InvariantCulture,
                                "CopilotOverlay: Skipped #{0} ({1}) — Grade {2} (ShowOnlyAPlus enabled)",
                                a.Id, a.Specialist, a.Grade));
                        continue;
                    }

                    bool isNew = !_activeAlerts.ContainsKey(a.Id);
                    _activeAlerts[a.Id] = a;
                    changed = true;

                    if (isNew)
                    {
                        string tp1Log = !double.IsNaN(a.Tp1Px)
                            ? string.Format(CultureInfo.InvariantCulture, " TP1 {0:0.00}", a.Tp1Px)
                            : "";
                        string szLog = !string.IsNullOrEmpty(a.SizingLabel) ? (" | " + a.SizingLabel) : "";
                        string magLog = !string.IsNullOrEmpty(a.MagnetText) ? (" | " + a.MagnetText) : "";
                        Print(string.Format(CultureInfo.InvariantCulture,
                            "CopilotOverlay: Drawing #{0} {1} [{2}/{3}]{4} {5} @ {6:0.00} SL {7:0.00}{8} TP {9:0.00}{10}",
                            a.Id, a.Specialist, a.Tier, a.Grade, szLog, a.Side, a.EntryPx, a.StopPx, tp1Log, a.TgtPx, magLog));
                    }
                }
            }

            if (changed)
                ScheduleRedraw();
        }

        private void ScheduleRedraw()
        {
            try
            {
                if (State == State.Realtime)
                    TriggerCustomEvent(o => RedrawAllOverlays(), null);
            }
            catch { }
        }

        private void RedrawAllOverlays()
        {
            if (!_isNqChart || CurrentBar < 1)
                return;

            foreach (string tag in _drawnTags)
                RemoveDrawObject(tag);
            _drawnTags.Clear();

            List<OverlayAlert> snapshot;
            lock (_alertLock)
                snapshot = new List<OverlayAlert>(_activeAlerts.Values);

            if (snapshot.Count == 0)
                return;

            var labelFont = new SimpleFont("Segoe UI", 11) { Bold = true };
            var bannerFont = new SimpleFont("Segoe UI", 11);
            var bannerLines = new List<string>();

            foreach (var a in snapshot)
            {
                string prefix = "CopilotOvl_" + a.Id + "_";
                bool isLong = a.Side == "LONG";
                string scalpTag = a.PreOpenScalp ? " [PRE-OPEN SCALP]" : "";
                string tp1Tag = a.Tp1Hit
                    ? (a.RunnerStatus == "BE HIT" ? " [TP1 -> BE HIT]" : " [TP1 HIT -> BE]")
                    : "";
                string cutTag = a.EarlyCutWarn ? " [CUT? 3m]" : "";
                string flagsTag = scalpTag + tp1Tag + cutTag;
                string shortTitle = string.Format(CultureInfo.InvariantCulture,
                    "#{0} {1} [{2}] {3:0.0}%{4}", a.Id, a.Specialist, a.Grade, a.PctRank, flagsTag);

                double riskPts = Math.Abs(a.EntryPx - a.StopPx);
                bool hasFixedTp = !double.IsNaN(a.TgtPx);
                double rewPts = hasFixedTp ? Math.Abs(a.TgtPx - a.EntryPx) : 0.0;

                // Entry line (Blue dashed)
                string tEnt = prefix + "ENT";
                Draw.HorizontalLine(this, tEnt, false, a.EntryPx, Brushes.DodgerBlue, DashStyleHelper.Dash, 2);
                _drawnTags.Add(tEnt);

                string tEntLbl = prefix + "ENT_L";
                string szEntryTag = !string.IsNullOrEmpty(a.SizingLabel) ? (" | " + a.SizingLabel) : "";
                Draw.Text(this, tEntLbl, false,
                    string.Format(CultureInfo.InvariantCulture, "  #{0} {1} {2:0.00} ({3}){4}{5}", a.Id, a.Side, a.EntryPx, a.Grade, szEntryTag, flagsTag),
                    0, a.EntryPx, isLong ? 12 : -12, Brushes.DodgerBlue, labelFont,
                    TextAlignment.Left, Brushes.Transparent, Brushes.Transparent, 0);
                _drawnTags.Add(tEntLbl);

                // Stop-Loss line (Crimson solid)
                string tSl = prefix + "SL";
                Draw.HorizontalLine(this, tSl, false, a.StopPx, Brushes.Crimson, DashStyleHelper.Solid, 2);
                _drawnTags.Add(tSl);

                string tSlLbl = prefix + "SL_L";
                Draw.Text(this, tSlLbl, false,
                    string.Format(CultureInfo.InvariantCulture, "  SL {0:0.00} (-{1:0.0} pts)", a.StopPx, riskPts),
                    0, a.StopPx, isLong ? -12 : 12, Brushes.Crimson, labelFont,
                    TextAlignment.Left, Brushes.Transparent, Brushes.Transparent, 0);
                _drawnTags.Add(tSlLbl);

                // Optional TP1 (+1.0R) scale-out line on trend shorts (MediumAquamarine dashed)
                string tp1Banner = "";
                if (!double.IsNaN(a.Tp1Px))
                {
                    Brush tp1Brush = a.Tp1Hit ? Brushes.LimeGreen : Brushes.MediumAquamarine;
                    string tTp1 = prefix + "TP1";
                    Draw.HorizontalLine(this, tTp1, false, a.Tp1Px, tp1Brush, DashStyleHelper.Dash, 2);
                    _drawnTags.Add(tTp1);

                    string tTp1Lbl = prefix + "TP1_L";
                    string tp1LblTxt = a.Tp1Hit
                        ? string.Format(CultureInfo.InvariantCulture, "  TP1 {0:0.00} [HIT -> BE]", a.Tp1Px)
                        : string.Format(CultureInfo.InvariantCulture, "  TP1 {0:0.00} (+1.0R · 50% -> BE)", a.Tp1Px);
                    Draw.Text(this, tTp1Lbl, false, tp1LblTxt,
                        0, a.Tp1Px, isLong ? 12 : -12, tp1Brush, labelFont,
                        TextAlignment.Left, Brushes.Transparent, Brushes.Transparent, 0);
                    _drawnTags.Add(tTp1Lbl);

                    tp1Banner = string.Format(CultureInfo.InvariantCulture, " | TP1 {0:0.00}", a.Tp1Px);
                }

                // Take-Profit line (LimeGreen solid) or Dynamic Trail line (MediumAquamarine dashed)
                string tpBanner;
                if (hasFixedTp)
                {
                    string tTp = prefix + "TP";
                    Draw.HorizontalLine(this, tTp, false, a.TgtPx, Brushes.LimeGreen, DashStyleHelper.Solid, 2);
                    _drawnTags.Add(tTp);

                    string tTpLbl = prefix + "TP_L";
                    Draw.Text(this, tTpLbl, false,
                        string.Format(CultureInfo.InvariantCulture, "  TP {0:0.00} (+{1:0.0} pts)", a.TgtPx, rewPts),
                        0, a.TgtPx, isLong ? 12 : -12, Brushes.LimeGreen, labelFont,
                        TextAlignment.Left, Brushes.Transparent, Brushes.Transparent, 0);
                    _drawnTags.Add(tTpLbl);
                    tpBanner = string.Format(CultureInfo.InvariantCulture, "TP {0:0.00}", a.TgtPx);
                }
                else if (!double.IsNaN(a.TrailPx))
                {
                    string tTr = prefix + "TRAIL";
                    Draw.HorizontalLine(this, tTr, false, a.TrailPx, Brushes.MediumAquamarine, DashStyleHelper.Dash, 2);
                    _drawnTags.Add(tTr);

                    string tTrLbl = prefix + "TRAIL_L";
                    Draw.Text(this, tTrLbl, false,
                        string.Format(CultureInfo.InvariantCulture, "  TRAIL 2m EMA9 {0:0.00}", a.TrailPx),
                        0, a.TrailPx, isLong ? -12 : 12, Brushes.MediumAquamarine, labelFont,
                        TextAlignment.Left, Brushes.Transparent, Brushes.Transparent, 0);
                    _drawnTags.Add(tTrLbl);
                    tpBanner = string.Format(CultureInfo.InvariantCulture, "TRAIL 2m9 {0:0.00}", a.TrailPx);
                }
                else
                {
                    tpBanner = "TRAIL 2m9";
                }

                string szBanner = !string.IsNullOrEmpty(a.SizingLabel) ? (" | " + a.SizingLabel) : "";
                bannerLines.Add(string.Format(CultureInfo.InvariantCulture,
                    "{0}{1} | {2} @ {3:0.00} | SL {4:0.00}{5} | {6} | {7:+0.00;-0.00;0.00}R",
                    shortTitle, szBanner, a.Side, a.EntryPx, a.StopPx, tp1Banner, tpBanner, a.NetR));
                if (!string.IsNullOrEmpty(a.MagnetText))
                {
                    bannerLines.Add("   ! " + a.MagnetText);
                }
            }

            if (ShowBanner && bannerLines.Count > 0)
            {
                string tBan = "CopilotOvl_Banner";
                Draw.TextFixed(this, tBan, string.Join("\n", bannerLines),
                    TextPosition.TopRight, Brushes.WhiteSmoke, bannerFont,
                    Brushes.SteelBlue, Brushes.Black, 80);
                _drawnTags.Add(tBan);
            }
        }

        // --- Zero-dependency JSON array/object extractor ---

        private static void ExtractAlertsFromArray(string json, string arrayKey, List<OverlayAlert> results)
        {
            string marker = "\"" + arrayKey + "\"";
            int keyIdx = json.IndexOf(marker, StringComparison.Ordinal);
            if (keyIdx < 0) return;

            int arrStart = json.IndexOf('[', keyIdx + marker.Length);
            if (arrStart < 0) return;

            int depth = 0;
            bool inStr = false;
            bool esc = false;
            int objStart = -1;

            for (int i = arrStart + 1; i < json.Length; i++)
            {
                char ch = json[i];
                if (esc) { esc = false; continue; }
                if (ch == '\\' && inStr) { esc = true; continue; }
                if (ch == '"') { inStr = !inStr; continue; }
                if (inStr) continue;

                if (ch == '{')
                {
                    if (depth == 0) objStart = i;
                    depth++;
                }
                else if (ch == '}')
                {
                    depth--;
                    if (depth == 0 && objStart >= 0)
                    {
                        string objJson = json.Substring(objStart, i - objStart + 1);
                        var alert = ParseSingleAlert(objJson);
                        if (alert != null)
                            results.Add(alert);
                        objStart = -1;
                    }
                }
                else if (ch == ']' && depth == 0)
                {
                    break;
                }
            }
        }

        private static OverlayAlert ParseSingleAlert(string objJson)
        {
            int id = (int)ExtractDouble(objJson, "id", -1);
            if (id <= 0) return null;

            double entry = ExtractDouble(objJson, "entry_px", double.NaN);
            double stop = ExtractDouble(objJson, "stop_px", double.NaN);
            double tgt = ExtractDouble(objJson, "tgt_px", double.NaN);
            string exitMode = ExtractString(objJson, "exit_mode", "fixed");
            bool isTrail = !string.Equals(exitMode, "fixed", StringComparison.OrdinalIgnoreCase);
            if (double.IsNaN(entry) || double.IsNaN(stop) || (!isTrail && double.IsNaN(tgt)))
                return null;

            return new OverlayAlert
            {
                Id = id,
                Specialist = ExtractString(objJson, "specialist", "Alert"),
                Side = ExtractString(objJson, "side", "SHORT"),
                Tier = ExtractString(objJson, "tier", "LIVE"),
                Grade = ExtractString(objJson, "grade", "ALERT"),
                Status = ExtractString(objJson, "status", "OPEN"),
                TimeEt = ExtractString(objJson, "time_et", ""),
                EntryPx = entry,
                StopPx = stop,
                Tp1Px = ExtractDouble(objJson, "tp1_px", double.NaN),
                TgtPx = tgt,
                ExitMode = exitMode,
                TrailPx = ExtractDouble(objJson, "trail_px", double.NaN),
                PctRank = ExtractDouble(objJson, "pct_rank", 0.0),
                NetR = ExtractDouble(objJson, "net_r", 0.0),
                EarlyCutWarn = ExtractBool(objJson, "early_cut_warn", false),
                Tp1Hit = ExtractBool(objJson, "tp1_hit", false),
                RunnerStatus = ExtractString(objJson, "runner_status", ""),
                PreOpenScalp = ExtractBool(objJson, "pre_open_scalp", false),
                MagnetText = ExtractString(objJson, "magnet_text", ""),
                SizingLabel = ExtractString(objJson, "sizing_label", ""),
            };
        }

        private static string ExtractString(string json, string key, string fallback)
        {
            var m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
            if (!m.Success) return fallback;
            string raw = m.Groups[1].Value;
            if (raw.IndexOf("\\u", StringComparison.Ordinal) >= 0)
            {
                raw = Regex.Replace(raw, @"\\u([0-9a-fA-F]{4})",
                    u => ((char)Convert.ToInt32(u.Groups[1].Value, 16)).ToString());
            }
            return raw;
        }

        private static double ExtractDouble(string json, string key, double fallback)
        {
            var m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)");
            if (!m.Success) return fallback;
            return double.TryParse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double v)
                ? v
                : fallback;
        }

        private static bool ExtractBool(string json, string key, bool fallback)
        {
            var m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*(true|false)", RegexOptions.IgnoreCase);
            return m.Success ? m.Groups[1].Value.Equals("true", StringComparison.OrdinalIgnoreCase) : fallback;
        }
    }
}
