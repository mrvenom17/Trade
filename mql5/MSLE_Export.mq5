//+------------------------------------------------------------------+
//| MSLE_Export.mq5 - read-only data export for the MSLE Co-Pilot     |
//| An INDICATOR, not an Expert Advisor: MetaTrader 5 does not allow  |
//| trade functions in indicators, and this file calls none. It only  |
//| reads quotes, M1 bars and the account balance / equity and writes |
//| them to MQL5/Files for the dashboard (msle.copilot.FileFeed).     |
//| Install: copy to MQL5/Indicators, compile in MetaEditor (F7),     |
//| attach to ONE chart, keep that chart open.                        |
//+------------------------------------------------------------------+
#property copyright "MSLE"
#property version   "1.00"
#property indicator_chart_window
#property indicator_plots 0

input string InpSymbols = "EURUSD.pro,NAS100.pro,USDJPY.pro,XAUUSD.pro"; // broker symbol names, comma separated
input int    InpBars    = 44640;                                          // M1 bars per symbol (31 days)
input int    InpSeconds = 2;                                              // quote refresh, seconds

string   g_syms[];
datetime g_last[];

int OnInit()
  {
   int n = StringSplit(InpSymbols, ',', g_syms);
   ArrayResize(g_last, n);
   for(int i = 0; i < n; i++)
     {
      StringTrimLeft(g_syms[i]);
      StringTrimRight(g_syms[i]);
      SymbolSelect(g_syms[i], true);
      g_last[i] = 0;
     }
   EventSetTimer(MathMax(1, InpSeconds));
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { EventKillTimer(); }

int OnCalculate(const int rates_total, const int prev_calculated, const int begin, const double &price[])
  {
   return(rates_total);
  }

// server time - GMT, rounded to 15 min (the dashboard subtracts it to get UTC)
long ServerOffset()
  {
   long d = (long)TimeTradeServer() - (long)TimeGMT();
   return (long)(MathRound(d / 900.0) * 900);
  }

bool Publish(const string name, const string tmp)
  {
   return FileMove(tmp, 0, name, FILE_REWRITE);                              // atomic replace inside MQL5/Files
  }

bool WriteBars(const string sym)
  {
   MqlRates r[];
   ArraySetAsSeries(r, false);                                               // oldest first
   int n = CopyRates(sym, PERIOD_M1, 1, InpBars, r);                         // closed bars only
   if(n <= 0)
      return false;                                                          // history still loading: retry next tick
   int digits = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   string name = "msle_bars_" + sym + ".csv", tmp = name + ".tmp";
   int h = FileOpen(tmp, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
      return false;
   for(int i = 0; i < n; i++)
      FileWriteString(h, StringFormat("%I64d,%s,%s,%s,%s,%I64d,%d\n", (long)r[i].time, DoubleToString(r[i].open, digits),
                      DoubleToString(r[i].high, digits), DoubleToString(r[i].low, digits), DoubleToString(r[i].close, digits),
                      r[i].tick_volume, r[i].spread));
   double o = iOpen(sym, PERIOD_M1, 0);                                      // forming bar: its open only
   datetime t0 = iTime(sym, PERIOD_M1, 0);
   if(t0 > 0 && o > 0)
     {
      string px = DoubleToString(o, digits);
      FileWriteString(h, StringFormat("%I64d,%s,%s,%s,%s,0,%d\n", (long)t0, px, px, px, px,
                                      (int)SymbolInfoInteger(sym, SYMBOL_SPREAD)));
     }
   FileClose(h);
   return Publish(name, tmp);
  }

void OnTimer()
  {
   string q = StringFormat("A,%.2f,%.2f,%I64d,%I64d\n", AccountInfoDouble(ACCOUNT_BALANCE), AccountInfoDouble(ACCOUNT_EQUITY),
                           (long)TimeGMT(), ServerOffset());
   for(int i = 0; i < ArraySize(g_syms); i++)
     {
      string s = g_syms[i];
      MqlTick t;
      if(SymbolInfoTick(s, t))
        {
         int digits = (int)SymbolInfoInteger(s, SYMBOL_DIGITS);
         q += StringFormat("Q,%s,%s,%s,%I64d,%s\n", s, DoubleToString(t.bid, digits), DoubleToString(t.ask, digits),
                           (long)t.time, DoubleToString(SymbolInfoDouble(s, SYMBOL_POINT), digits));
        }
      datetime t0 = iTime(s, PERIOD_M1, 0);
      if(t0 != g_last[i] && WriteBars(s))                                    // bars rewritten once per new M1 bar
         g_last[i] = t0;
     }
   int h = FileOpen("msle_quotes.csv.tmp", FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
      return;
   FileWriteString(h, q);
   FileClose(h);
   Publish("msle_quotes.csv", "msle_quotes.csv.tmp");
  }
//+------------------------------------------------------------------+
