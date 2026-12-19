/*
 * CopilotStreamer.cs — NinjaTrader 8 Real-Time WebSocket Streamer (Phase 5C.1 Fix)
 * =================================================================================
 *
 * Fixes & Improvements:
 * * Active ReceiveAsync Loop: Runs a concurrent receive drain task on every
 *   WebSocket connection so .NET `ClientWebSocket` automatically answers Uvicorn
 *   Ping frames (eliminating the 40-second connect/disconnect loop).
 * * Chunked & Replayable Warmup: Splits historical warmup bars into 250-bar JSON
 *   chunks (~28 KB each) and caches them in memory. Whenever NT8 connects or
 *   reconnects (even after a Python restart), it automatically sends the warmup
 *   chunks so the sidecar never gets stuck waiting.
 * * Preserved Core Architecture: Single-chart multi-instrument (NQ/ES/YM),
 *   non-blocking background socket, zero external DLLs, 1s quote-test order flow.
 */

#region Using declarations
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Globalization;
using System.Net.WebSockets;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
#endregion

namespace NinjaTrader.NinjaScript.Indicators
{
    public class CopilotStreamer : Indicator
    {
		private class SecBucket
		{
			public bool HasPrice;
			public double Open;
			public double High;
			public double Low;
			public double Close;
			public long Vol;
			public long BuyVol;
			public long SellVol;
			public int Ntr;
			public int LargeNtr;
			public double SpreadSum;
			public int SpreadCnt;
			public double SpreadMax;
		}
		
        private readonly string[] _symNames = { "NQ", "ES", "YM" };
        private readonly int[] _largeThresh = { 5, 25, 10 };

        private double[] _lastBid;
        private double[] _lastAsk;
        private Dictionary<long, SecBucket>[] _secBuckets;
        private readonly object _bucketLock = new object();
		private long _lastNqSecEpoch;

        // Warmup state: chunked into 250-bar payloads and cached for reconnects
        private List<string> _warmupJsonBars;
        private List<string> _warmupChunks;
        private readonly object _warmupLock = new object();
        private bool _warmupBuilt;

        // Background WebSocket sender state
        private BlockingCollection<string> _sendQueue;
        private CancellationTokenSource _cts;
        private Task _senderTask;

        private const int WARMUP_CHUNK_SIZE = 250;

        [NinjaScriptProperty]
        [Display(Name = "ES Contract", Description = "ES contract ('AUTO' matches chart expiry, e.g. ES 03-27)", Order = 1, GroupName = "Copilot")]
        public string EsSymbol { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "YM Contract", Description = "YM contract ('AUTO' matches chart expiry, e.g. YM 03-27)", Order = 2, GroupName = "Copilot")]
        public string YmSymbol { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "WebSocket URL", Description = "Local Python Copilot sidecar endpoint", Order = 3, GroupName = "Copilot")]
        public string ServerUrl { get; set; }

        [NinjaScriptProperty]
        [Range(60, 4000)]
        [Display(Name = "Warmup Bars (1m)", Description = "Historical 1m bars to prime VWAP, EMAs & ETH PDH/PDL (2880 = ~2 sessions)", Order = 4, GroupName = "Copilot")]
        public int WarmupBars { get; set; }

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "Streams NQ/ES/YM 1m bars and 1s quote-test order flow to local Python Copilot.";
                Name = "CopilotStreamer";
                Calculate = Calculate.OnBarClose;
                IsOverlay = true;
                IsSuspendedWhileInactive = false;
                BarsRequiredToPlot = 1;

                EsSymbol = "AUTO";
                YmSymbol = "AUTO";
                ServerUrl = "ws://127.0.0.1:8000/ws/nt8";
                WarmupBars = 2880;
            }
            else if (State == State.Configure)
            {
                string resolvedEs = ResolveSecondarySymbol(EsSymbol, "ES");
                string resolvedYm = ResolveSecondarySymbol(YmSymbol, "YM");
                Print(string.Format("CopilotStreamer: Resolved secondary feeds -> {0}, {1} (chart: {2})",
                    resolvedEs, resolvedYm, Instrument != null ? Instrument.FullName : "?"));
                AddDataSeries(resolvedEs, BarsPeriodType.Minute, 1);
                AddDataSeries(resolvedYm, BarsPeriodType.Minute, 1);
            }
            else if (State == State.DataLoaded)
            {
                _lastBid = new double[3];
                _lastAsk = new double[3];
                _secBuckets = new Dictionary<long, SecBucket>[3];
                for (int i = 0; i < 3; i++)
                    _secBuckets[i] = new Dictionary<long, SecBucket>();

                _warmupJsonBars = new List<string>(WarmupBars * 3);
                _warmupChunks = new List<string>();
                _warmupBuilt = false;

                _sendQueue = new BlockingCollection<string>(boundedCapacity: 2048);
                _cts = new CancellationTokenSource();
                _senderTask = Task.Run(() => WebSocketLoopAsync(_cts.Token));
            }
            else if (State == State.Transition)
            {
                BuildAndEnqueueWarmupChunks();
            }
            else if (State == State.Terminated)
            {
                try
                {
                    _cts?.Cancel();
                    _sendQueue?.CompleteAdding();
                    _senderTask?.Wait(1500);
                }
                catch { }
                finally
                {
                    _cts?.Dispose();
                    _sendQueue?.Dispose();
                }
            }
        }

        protected override void OnMarketData(MarketDataEventArgs e)
        {
            if (State != State.Realtime)
                return;

            int bip = BarsInProgress;
            if (bip < 0 || bip > 2)
                return;

            if (e.MarketDataType == MarketDataType.Bid)
            {
                _lastBid[bip] = e.Price;
                return;
            }
            if (e.MarketDataType == MarketDataType.Ask)
            {
                _lastAsk[bip] = e.Price;
                return;
            }
            if (e.MarketDataType != MarketDataType.Last || e.Volume <= 0)
                return;

            double bid = _lastBid[bip] > 0 ? _lastBid[bip] : GetCurrentBid(bip);
            double ask = _lastAsk[bip] > 0 ? _lastAsk[bip] : GetCurrentAsk(bip);
            double last = e.Price;
            long vol = e.Volume;

            DateTime utc = e.Time.ToUniversalTime();
            long secEndEpoch = new DateTimeOffset(utc.Year, utc.Month, utc.Day, utc.Hour, utc.Minute, utc.Second, TimeSpan.Zero)
                                .ToUnixTimeSeconds() + 1;

            string completed1sJson = null;

			lock (_bucketLock)
			{
				if (bip == 0 && _lastNqSecEpoch > 0 && secEndEpoch > _lastNqSecEpoch)
				{
					if (_secBuckets[0].TryGetValue(_lastNqSecEpoch, out SecBucket done) && done.HasPrice)
					{
						string secIso = DateTimeOffset.FromUnixTimeSeconds(_lastNqSecEpoch)
							.ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture);
						completed1sJson = string.Format(CultureInfo.InvariantCulture,
							"{{\"type\":\"live_1s_bar\",\"bar\":{{\"sec_end_utc\":\"{0}\",\"o\":{1},\"h\":{2},\"l\":{3},\"c\":{4},\"v\":{5},\"buy_v\":{6},\"sell_v\":{7},\"large_ntr\":{8}}}}}",
							secIso, done.Open, done.High, done.Low, done.Close, done.Vol, done.BuyVol, done.SellVol, done.LargeNtr);
					}
				}
				if (bip == 0 && secEndEpoch > _lastNqSecEpoch)
					_lastNqSecEpoch = secEndEpoch;
	
				if (!_secBuckets[bip].TryGetValue(secEndEpoch, out SecBucket b))
				{
					b = new SecBucket();
					_secBuckets[bip][secEndEpoch] = b;
				}
	
				if (!b.HasPrice)
				{
					b.HasPrice = true;
					b.Open = b.High = b.Low = b.Close = last;
				}
				else
				{
					if (last > b.High) b.High = last;
					if (last < b.Low) b.Low = last;
					b.Close = last;
				}
	
				b.Vol += vol;
				b.Ntr += 1;
				if (vol >= _largeThresh[bip])
					b.LargeNtr += 1;
	
				if (ask > bid && bid > 0)
				{
					if (last >= ask) b.BuyVol += vol;
					else if (last <= bid) b.SellVol += vol;
	
					double spr = ask - bid;
					b.SpreadSum += spr;
					b.SpreadCnt += 1;
					if (spr > b.SpreadMax) b.SpreadMax = spr;
				}
			}
	
			if (completed1sJson != null)
				EnqueueMessage(completed1sJson);
        }

        protected override void OnBarUpdate()
        {
            int bip = BarsInProgress;
            if (bip < 0 || bip > 2 || CurrentBars[bip] < 1)
                return;

            string sym = _symNames[bip];
            DateTime barEndUtc = Times[bip][0].ToUniversalTime();
            string isoUtc = barEndUtc.ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture);

            if (State == State.Historical)
            {
                int barsRemaining = BarsArray[bip].Count - 1 - CurrentBars[bip];
                if (barsRemaining <= WarmupBars)
                {
                    _warmupJsonBars.Add(BuildWarmupBarJson(sym, isoUtc, Opens[bip][0], Highs[bip][0], Lows[bip][0], Closes[bip][0], Volumes[bip][0]));
                }
                return;
            }

            if (State == State.Realtime)
            {
                if (!_warmupBuilt)
                    BuildAndEnqueueWarmupChunks();

                long barEndEpoch = new DateTimeOffset(barEndUtc).ToUnixTimeSeconds();
                string barJson = BuildLiveBarJson(
                    bip, sym, isoUtc, barEndEpoch,
                    Opens[bip][0], Highs[bip][0], Lows[bip][0], Closes[bip][0], Volumes[bip][0]
                );
                EnqueueMessage("{\"type\":\"live_bar\",\"bar\":" + barJson + "}");
            }
        }

        private string ResolveSecondarySymbol(string configured, string root)
        {
            string val = (configured ?? string.Empty).Trim();
            if (!string.IsNullOrEmpty(val) && !val.Equals("AUTO", StringComparison.OrdinalIgnoreCase))
                return val;

            // Mirror the exact MM-YY contract month on the primary chart (handles early rollover week!)
            if (Instrument != null)
            {
                string full = Instrument.FullName ?? string.Empty;
                var m = Regex.Match(full, @"\b(\d{2}-\d{2})\b");
                if (m.Success)
                    return root + " " + m.Groups[1].Value;

                if (Instrument.Expiry > DateTime.MinValue && Instrument.Expiry.Year >= 2020)
                    return root + " " + Instrument.Expiry.ToString("MM-yy", CultureInfo.InvariantCulture);
            }
            return root + " ##-##";
        }

        private void BuildAndEnqueueWarmupChunks()
        {
            List<string> chunksToSend;
            lock (_warmupLock)
            {
                if (_warmupBuilt) return;
                _warmupBuilt = true;

                if (_warmupJsonBars == null || _warmupJsonBars.Count == 0)
                    return;

                // Split into 250-bar chunks (~28 KB each) so messages stay small and fast
                for (int start = 0; start < _warmupJsonBars.Count; start += WARMUP_CHUNK_SIZE)
                {
                    int end = Math.Min(start + WARMUP_CHUNK_SIZE, _warmupJsonBars.Count);
                    var sb = new StringBuilder((end - start) * 110);
                    sb.Append("{\"type\":\"warmup_batch\",\"bars\":[");
                    for (int i = start; i < end; i++)
                    {
                        if (i > start) sb.Append(',');
                        sb.Append(_warmupJsonBars[i]);
                    }
                    sb.Append("]}");
                    _warmupChunks.Add(sb.ToString());
                }

                Print(string.Format("CopilotStreamer: Built {0} warmup chunks ({1} bars).", _warmupChunks.Count, _warmupJsonBars.Count));
                _warmupJsonBars.Clear();
                chunksToSend = new List<string>(_warmupChunks);
            }

            foreach (string chunk in chunksToSend)
                EnqueueMessage(chunk);
        }

        private string BuildWarmupBarJson(string sym, string isoUtc, double o, double h, double l, double c, double v)
        {
            var inv = CultureInfo.InvariantCulture;
            return string.Format(inv,
                "{{\"symbol\":\"{0}\",\"bar_end_utc\":\"{1}\",\"o\":{2},\"h\":{3},\"l\":{4},\"c\":{5},\"v\":{6}}}",
                sym, isoUtc, o, h, l, c, v);
        }

        private string BuildLiveBarJson(int bip, string sym, string isoUtc, long barEndEpoch,
                                        double o, double h, double l, double c, double v)
        {
            long vol1m = 0, dlt1m = 0;
            int ntr1m = 0, large1m = 0, activeSecs = 0, posSecs = 0;
            double spreadSum1m = 0, spreadMax1m = 0;
            int spreadCnt1m = 0;
            double maxAbsDlt1s = 0;
            var deltas1s = new List<double>(60);

            long vol5 = 0, dlt5 = 0, vol15 = 0, dlt15 = 0, vol30 = 0, dlt30 = 0;
            int ntr5 = 0, ntr15 = 0, large15 = 0, ntr30 = 0;
            double spreadSum15 = 0;
            int spreadCnt15 = 0;

            lock (_bucketLock)
            {
                var dict = _secBuckets[bip];
                var toRemove = new List<long>();

                foreach (var kv in dict)
                {
                    long sec = kv.Key;
                    SecBucket b = kv.Value;

                    if (sec <= barEndEpoch - 120)
                    {
                        toRemove.Add(sec);
                        continue;
                    }

                    long secsFromEnd = barEndEpoch - sec;
                    if (secsFromEnd < 0 || secsFromEnd >= 60)
                        continue;

                    long d = b.BuyVol - b.SellVol;
                    vol1m += b.Vol;
                    dlt1m += d;
                    ntr1m += b.Ntr;
                    large1m += b.LargeNtr;
                    activeSecs += 1;
                    if (d > 0) posSecs += 1;

                    deltas1s.Add(d);
                    if (Math.Abs(d) > maxAbsDlt1s) maxAbsDlt1s = Math.Abs(d);

                    if (b.SpreadCnt > 0)
                    {
                        spreadSum1m += b.SpreadSum;
                        spreadCnt1m += b.SpreadCnt;
                        if (b.SpreadMax > spreadMax1m) spreadMax1m = b.SpreadMax;
                    }

                    if (secsFromEnd < 30) { vol30 += b.Vol; dlt30 += d; ntr30 += b.Ntr; }
                    if (secsFromEnd < 15)
                    {
                        vol15 += b.Vol; dlt15 += d; ntr15 += b.Ntr; large15 += b.LargeNtr;
                        spreadSum15 += b.SpreadSum; spreadCnt15 += b.SpreadCnt;
                    }
                    if (secsFromEnd < 5) { vol5 += b.Vol; dlt5 += d; ntr5 += b.Ntr; }
                }

                foreach (long oldKey in toRemove)
                    dict.Remove(oldKey);
            }

            double dltStd = 0.0;
            if (deltas1s.Count > 1)
            {
                double mean = (double)dlt1m / deltas1s.Count;
                double sumSq = 0.0;
                for (int i = 0; i < deltas1s.Count; i++)
                {
                    double diff = deltas1s[i] - mean;
                    sumSq += diff * diff;
                }
                dltStd = Math.Sqrt(sumSq / deltas1s.Count);
            }

            string F(double val) => double.IsNaN(val) || double.IsInfinity(val)
                ? "null"
                : val.ToString("G", CultureInfo.InvariantCulture);

            double dltRatio1m = vol1m > 0 ? (double)dlt1m / vol1m : double.NaN;
            double avgSz1m = ntr1m > 0 ? (double)vol1m / ntr1m : double.NaN;
            double sprMean1m = spreadCnt1m > 0 ? spreadSum1m / spreadCnt1m : double.NaN;
            double posRatio = activeSecs > 0 ? (double)posSecs / activeSecs : double.NaN;

            double dltRatio5s = vol5 > 0 ? (double)dlt5 / vol5 : double.NaN;
            double dltRatio15s = vol15 > 0 ? (double)dlt15 / vol15 : double.NaN;
            double dltRatio30s = vol30 > 0 ? (double)dlt30 / vol30 : double.NaN;
            double spr15s = spreadCnt15 > 0 ? spreadSum15 / spreadCnt15 : double.NaN;

            return string.Format(CultureInfo.InvariantCulture,
                "{{\"symbol\":\"{0}\",\"bar_end_utc\":\"{1}\",\"o\":{2},\"h\":{3},\"l\":{4},\"c\":{5},\"v\":{6}," +
                "\"vol_1m\":{7},\"delta_1m\":{8},\"delta_ratio_1m\":{9},\"ntr_1m\":{10},\"avg_sz_1m\":{11}," +
                "\"large_ntr_1m\":{12},\"spread_mean_1m\":{13},\"spread_max_1m\":{14},\"active_secs_1m\":{15}," +
                "\"delta_1s_std\":{16},\"max_abs_delta_1s\":{17},\"pos_delta_sec_ratio\":{18}," +
                "\"dlt_ratio_5s\":{19},\"ntr_5s\":{20},\"dlt_ratio_15s\":{21},\"ntr_15s\":{22}," +
                "\"large_ntr_15s\":{23},\"spread_15s\":{24},\"dlt_ratio_30s\":{25},\"ntr_30s\":{26}}}",
                sym, isoUtc, F(o), F(h), F(l), F(c), F(v),
                vol1m, dlt1m, F(dltRatio1m), ntr1m, F(avgSz1m),
                large1m, F(sprMean1m), F(spreadMax1m), activeSecs,
                F(dltStd), F(maxAbsDlt1s), F(posRatio),
                F(dltRatio5s), ntr5, F(dltRatio15s), ntr15,
                large15, F(spr15s), F(dltRatio30s), ntr30
            );
        }

        private void EnqueueMessage(string json)
        {
            if (_sendQueue == null || _sendQueue.IsAddingCompleted) return;
            if (!_sendQueue.TryAdd(json))
            {
                _sendQueue.TryTake(out _);
                _sendQueue.TryAdd(json);
            }
        }

        private async Task ReceiveDrainLoopAsync(ClientWebSocket ws, CancellationTokenSource connCts)
        {
            // Keeping an active ReceiveAsync call forces .NET ClientWebSocket to
            // automatically respond to server Ping frames with Pong frames.
            byte[] buf = new byte[1024];
            try
            {
                while (ws.State == WebSocketState.Open && !connCts.Token.IsCancellationRequested)
                {
                    var res = await ws.ReceiveAsync(new ArraySegment<byte>(buf), connCts.Token).ConfigureAwait(false);
                    if (res.MessageType == WebSocketMessageType.Close)
                        break;
                }
            }
            catch { }
            finally
            {
                try { connCts.Cancel(); } catch { }
            }
        }

        private async Task WebSocketLoopAsync(CancellationToken token)
        {
            while (!token.IsCancellationRequested)
            {
                using (var ws = new ClientWebSocket())
                using (var connCts = CancellationTokenSource.CreateLinkedTokenSource(token))
                {
                    try
                    {
                        ws.Options.KeepAliveInterval = TimeSpan.FromSeconds(15);
                        await ws.ConnectAsync(new Uri(ServerUrl), token).ConfigureAwait(false);
                        Print("CopilotStreamer: Connected to " + ServerUrl);

                        // Start background receive loop to handle server Pings
                        Task recvTask = Task.Run(() => ReceiveDrainLoopAsync(ws, connCts));

                        // Re-send cached warmup chunks on every fresh connect/reconnect
                        List<string> cachedChunks = null;
                        lock (_warmupLock)
                        {
                            if (_warmupBuilt && _warmupChunks.Count > 0)
                                cachedChunks = new List<string>(_warmupChunks);
                        }
                        if (cachedChunks != null)
                        {
                            foreach (string chunk in cachedChunks)
                            {
                                byte[] bytes = Encoding.UTF8.GetBytes(chunk);
                                await ws.SendAsync(new ArraySegment<byte>(bytes), WebSocketMessageType.Text, true, connCts.Token)
                                        .ConfigureAwait(false);
                            }
                        }

                        // Drain live bar queue
                        while (ws.State == WebSocketState.Open && !connCts.Token.IsCancellationRequested)
                        {
                            if (_sendQueue.TryTake(out string msg, 250, connCts.Token))
                            {
                                byte[] bytes = Encoding.UTF8.GetBytes(msg);
                                await ws.SendAsync(new ArraySegment<byte>(bytes), WebSocketMessageType.Text, true, connCts.Token)
                                        .ConfigureAwait(false);
                            }
                        }

                        connCts.Cancel();
                        try { await recvTask.ConfigureAwait(false); } catch { }
                    }
                    catch (OperationCanceledException)
                    {
                        if (token.IsCancellationRequested) break;
                    }
                    catch (Exception ex)
                    {
                        Print("CopilotStreamer: Reconnecting in 3s (" + ex.Message + ")");
                    }

                    if (!token.IsCancellationRequested)
                    {
                        try { await Task.Delay(3000, token).ConfigureAwait(false); }
                        catch (OperationCanceledException) { break; }
                    }
                }
            }
        }
    }
}