from flask import Flask, request, jsonify
from flask_cors import CORS
import yfinance as yf
import numpy as np
import pandas as pd
from collections import defaultdict
import pandas_market_calendars as mcal
from datetime import datetime, timedelta
import logging
from functools import lru_cache
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# ================= Configuration ===================
class Config:
    """Configuration constants for trading indicators and analysis"""
    RSI_PERIOD = 2
    RSI_SUM_PERIOD = 5
    SMA_PERIOD = 200
    DEMARK_LOOKBACK = 4
    HIGH_INDICATOR_PERIOD = 99
    SEASONALITY_MAX_HOLD = 15
    DEFAULT_HISTORY_DAYS = 20
    MONTH_LOOKBACK = 21  # Trading days
    
    # RSI thresholds
    RSI_OVERSOLD = 20
    RSI_OVERBOUGHT = 80
    
    # Cache settings
    CACHE_TIMEOUT = 300  # 5 minutes

# ================= Validation Functions ===================

def validate_ticker(ticker):
    """Validate ticker symbol format"""
    if not ticker or not isinstance(ticker, str):
        return False
    ticker = ticker.strip().upper()
    return len(ticker) <= 5 and ticker.isalpha()

def validate_data(df):
    """Validate DataFrame has required data"""
    if df.empty:
        return False
    required_columns = ['Close', 'Open']
    return all(col in df.columns for col in required_columns)

# ================= Enhanced Technical Indicators ===================

def calculate_streaks(closes):
    """
    Calculate consecutive up/down streaks with improved edge case handling
    Positive: consecutive up days, Negative: consecutive down days
    """
    if len(closes) < 2:
        return [0] * len(closes)
    
    streaks = [0]
    for i in range(1, len(closes)):
        if np.isnan(closes[i]) or np.isnan(closes[i-1]):
            streaks.append(0)
            continue
            
        if closes[i] > closes[i-1]:
            streaks.append(streaks[-1] + 1 if streaks[-1] >= 0 else 1)
        elif closes[i] < closes[i-1]:
            streaks.append(streaks[-1] - 1 if streaks[-1] <= 0 else -1)
        else:
            streaks.append(0)
    
    return streaks

def calculate_demark(closes, lookback=Config.DEMARK_LOOKBACK):
    """
    Calculate DeMark Sequential with proper initialization
    """
    n = len(closes)
    if n < lookback + 1:
        return [0] * n
    
    streaks = [0] * n
    for i in range(lookback, n):
        if np.isnan(closes[i]) or np.isnan(closes[i-lookback]):
            streaks[i] = 0
            continue
            
        if closes[i] > closes[i-lookback]:
            streaks[i] = streaks[i-1] + 1 if streaks[i-1] > 0 else 1
        elif closes[i] < closes[i-lookback]:
            streaks[i] = streaks[i-1] - 1 if streaks[i-1] < 0 else -1
        else:
            streaks[i] = 0
    
    return streaks

def calculate_rsi(series, period=Config.RSI_PERIOD):
    """
    Calculate RSI using Wilder's smoothing method
    """
    if len(series) < period + 1:
        return pd.Series([np.nan] * len(series), index=series.index)
    
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    # First average using SMA
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    
    # Apply Wilder's smoothing
    for i in range(period, len(series)):
        if i > period and not np.isnan(avg_gain.iloc[i-1]):
            avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period - 1) + gain.iloc[i]) / period
            avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period - 1) + loss.iloc[i]) / period
    
    # Calculate RSI
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    
    # Handle edge cases
    rsi = rsi.fillna(50)  # Neutral RSI for NaN values
    rsi = rsi.clip(0, 100)  # Ensure RSI stays in valid range
    
    return rsi.round()

def forward_returns_grouped(labels, opens, horizons=[1, 3, 5, 10, 20]):
    """
    Calculate forward returns grouped by label with enhanced statistics
    """
    grouped = defaultdict(lambda: {str(h): [] for h in horizons})
    n = len(opens)
    
    for i in range(len(labels) - 1):
        group = labels[i]
        if group is None or pd.isna(group):
            continue
            
        entry = i + 1
        if entry >= n or opens[entry] <= 0:
            continue
            
        for h in horizons:
            exit_idx = entry + h
            if exit_idx < n and opens[exit_idx] > 0:
                ret = (opens[exit_idx] / opens[entry]) - 1
                if not np.isnan(ret):
                    grouped[group][str(h)].append(ret)
    
    return grouped

def summarize_grouped_returns(grouped):
    """
    Enhanced summary with additional statistics for trader insights
    """
    summary = {}
    
    for group, horizons in grouped.items():
        summary[group] = {}
        
        for h, rets in horizons.items():
            if rets and len(rets) > 0:
                rets_array = np.array(rets)
                
                # Calculate comprehensive statistics
                summary[group][h] = {
                    "avg_return": round(np.mean(rets_array) * 100, 2),
                    "pct_profitable": int(round(np.mean(rets_array > 0) * 100)),
                    "count": len(rets)
                }
            else:
                summary[group][h] = {
                    "avg_return": None,
                    "pct_profitable": None,
                    "count": 0
                }
    
    return summary

# Categorization functions
def categorize_streak(s):
    """Enhanced streak categorization"""
    if s >= 5:
        return "≥5"
    elif s >= 3:
        return "3-4"
    elif s >= 1:
        return "1-2"
    elif s == 0:
        return "0"
    elif s >= -2:
        return "-1--2"
    elif s >= -4:
        return "-3--4"
    else:
        return "≤-5"

def categorize_rsi_sum(val):
    """RSI sum categorization with market regime context"""
    if val is None or np.isnan(val):
        return None
    
    if val < 50:
        return "<50"
    elif val < 100:
        return "50-<100"
    elif val < 200:
        return "100-<200"
    elif val < 300:
        return "200-<300"
    elif val < 400:
        return "300-<400"
    elif val < 450:
        return "400-<450"
    else:
        return "≥450"

def categorize_demark(val):
    """Enhanced DeMark categorization"""
    return str(val)  # Keep as string for grouping
# ================= Seasonality Analysis ===================

@lru_cache(maxsize=12)
def get_trading_calendar(year):
    """Cache trading calendar for performance"""
    try:
        nyse = mcal.get_calendar("NYSE")
        start = f"{year}-01-01"
        end = f"{year}-12-31"
        schedule = nyse.schedule(start_date=start, end_date=end)
        return schedule
    except Exception as e:
        logger.error(f"Error getting trading calendar: {e}")
        return None

def calculate_seasonality(opens, dates, max_hold=Config.SEASONALITY_MAX_HOLD, year=None):
    """
    Enhanced seasonality calculation with statistical significance
    Returns raw decimal values (0-1 for profitable percentage)
    """
    try:
        df = pd.DataFrame({"Open": opens}, index=pd.to_datetime(dates))
        df["year"] = df.index.year
        df["dnum"] = df.groupby("year").cumcount() + 1
        
        # Initialize results
        results_avg = defaultdict(lambda: {str(h): [] for h in range(1, max_hold + 1)})
        results_prof = defaultdict(lambda: {str(h): [] for h in range(1, max_hold + 1)})
        
        for i in range(len(df)):
            start_price = df["Open"].iloc[i]
            if start_price <= 0:
                continue
                
            dnum = int(df["dnum"].iloc[i])
            
            for h in range(1, max_hold + 1):
                if i + h < len(df):
                    end_price = df["Open"].iloc[i + h]
                    if end_price > 0:
                        ret = (end_price / start_price) - 1
                        results_avg[dnum][str(h)].append(ret)
                        results_prof[dnum][str(h)].append(1 if ret > 0 else 0)
        
        # Calculate statistics
        avg_returns = {}
        pct_profitable = {}
        counts = {}
        
        for dnum in results_avg:
            avg_returns[dnum] = {}
            pct_profitable[dnum] = {}
            
            for h in results_avg[dnum]:
                values = results_avg[dnum][h]
                if values:
                    avg_returns[dnum][h] = np.mean(values)  # Return raw decimal
                    pct_profitable[dnum][h] = np.mean(results_prof[dnum][h])  # Return raw decimal
                else:
                    avg_returns[dnum][h] = None
                    pct_profitable[dnum][h] = None
            
            counts[dnum] = len(results_avg[dnum]["1"]) if results_avg[dnum]["1"] else 0
        
        # Get current year calendar
        current_year = year if year else datetime.now().year
        schedule = get_trading_calendar(current_year)
        
        if schedule is not None:
            all_days = schedule.index
            date_map = {i + 1: all_days[i].strftime("%Y-%m-%d") 
                       for i in range(min(len(all_days), 252))}  # Cap at ~252 trading days
        else:
            date_map = {}
        
        return avg_returns, pct_profitable, counts, date_map
        
    except Exception as e:
        logger.error(f"Error in seasonality calculation: {e}")
        return {}, {}, {}, {}

# ================= 99-Day High Indicator Strategy ===================

def calculate_99d_signals_and_stats(closes, dates):
    """
    Calculate 99-day high breakout signals and performance statistics
    """
    try:
        df = pd.DataFrame({"Close": closes}, index=pd.to_datetime(dates))
        
        # Calculate rolling 99-day high
        df["99d_high"] = df["Close"].rolling(
            window=Config.HIGH_INDICATOR_PERIOD, 
            min_periods=Config.HIGH_INDICATOR_PERIOD
        ).max()
        
        signals = []
        phase = None
        entry_price = None
        prev_high = None
        trades = []
        
        for i in range(len(df)):
            high = df["99d_high"].iloc[i]
            if np.isnan(high):
                continue
                
            if prev_high is None:
                prev_high = high
                continue
            
            # Determine phase change
            if high > prev_high:
                new_phase = "bullish"
            elif high < prev_high:
                new_phase = "bearish"
            else:
                new_phase = phase
            
            # Record phase changes
            if new_phase != phase and new_phase is not None:
                signal = {
                    "date": df.index[i].strftime("%Y-%m-%d"),
                    "phase": new_phase,
                    "close": round(float(df["Close"].iloc[i]), 2)
                }
                
                # Track entry for bullish phase
                if new_phase == "bullish":
                    entry_price = df["Close"].iloc[i]
                
                # Calculate return when exiting bullish phase
                elif phase == "bullish" and new_phase == "bearish" and entry_price is not None:
                    exit_price = df["Close"].iloc[i]
                    ret = (exit_price / entry_price) - 1
                    signal["bullish_return"] = round(ret * 100, 2)
                    trades.append(ret)
                    entry_price = None
                
                signals.append(signal)
                phase = new_phase
            
            prev_high = high
        
        # Handle open position
        if phase == "bullish" and entry_price is not None and len(df) > 0:
            exit_price = df["Close"].iloc[-1]
            ret = (exit_price / entry_price) - 1
            signals.append({
                "date": df.index[-1].strftime("%Y-%m-%d"),
                "phase": "bullish (current)",
                "close": round(float(exit_price), 2),
                "bullish_return": round(ret * 100, 2)
            })
            trades.append(ret)
        
        # Calculate strategy statistics
        stats = calculate_strategy_stats(trades, closes)
        
        # Sort signals by date (most recent first)
        signals_sorted = sorted(signals, key=lambda x: x["date"], reverse=True)
        
        return (phase if phase else "N/A"), signals_sorted, stats
        
    except Exception as e:
        logger.error(f"Error in 99-day signal calculation: {e}")
        return "N/A", [], {}
def calculate_strategy_stats(trades, closes):
    """Calculate comprehensive strategy performance statistics"""
    try:
        # Strategy returns
        if trades:
            cum_return = np.prod([1 + r for r in trades]) - 1
            
            # Build equity curve
            equity_curve = [1.0]
            running_value = 1.0
            for ret in trades:
                running_value *= (1 + ret)
                equity_curve.append(running_value)
            
            # Calculate max drawdown
            peak = 1.0
            max_drawdown = 0
            for value in equity_curve:
                peak = max(peak, value)
                drawdown = (value - peak) / peak
                max_drawdown = min(max_drawdown, drawdown)
        else:
            cum_return = 0
            max_drawdown = 0
        
        # Buy & Hold statistics
        if len(closes) > 0:
            buyhold_return = (closes[-1] / closes[0]) - 1
            
            # Buy & hold equity curve
            bh_curve = closes / closes[0]
            bh_peak = np.maximum.accumulate(bh_curve)
            bh_drawdowns = (bh_curve - bh_peak) / bh_peak
            bh_max_drawdown = bh_drawdowns.min()
        else:
            buyhold_return = 0
            bh_max_drawdown = 0
        
        return {
            "bullish_cum_return": round(cum_return * 100, 2),
            "bullish_max_dd": round(max_drawdown * 100, 2),
            "buyhold_return": round(buyhold_return * 100, 2),
            "buyhold_max_dd": round(bh_max_drawdown * 100, 2),
            "trade_count": len(trades),
            "avg_trade": round(np.mean(trades) * 100, 2) if trades else 0,
            "win_rate": round(np.mean([t > 0 for t in trades]) * 100, 2) if trades else 0
        }
    except Exception as e:
        logger.error(f"Error calculating strategy stats: {e}")
        return {
            "bullish_cum_return": 0,
            "bullish_max_dd": 0,
            "buyhold_return": 0,
            "buyhold_max_dd": 0,
            "trade_count": 0,
            "avg_trade": 0,
            "win_rate": 0
        }

# ================= Main API Route ===================

@app.route("/stock")
def get_stock():
    """
    Main API endpoint for stock analysis
    Enhanced with better error handling and data validation
    """
    # Get and validate parameters
    ticker = request.args.get("ticker", "").strip().upper()
    days = request.args.get("days", Config.DEFAULT_HISTORY_DAYS, type=int)
    
    # Validate ticker
    if not ticker:
        return jsonify({"error": "Ticker symbol is required"}), 400
    
    if not validate_ticker(ticker):
        return jsonify({"error": "Invalid ticker format. Use 1-5 letters only."}), 400
    
    # Validate days parameter
    if days < 1 or days > 252:
        days = Config.DEFAULT_HISTORY_DAYS
    
    try:
        # Fetch stock data
        logger.info(f"Fetching data for {ticker}")
        stock = yf.Ticker(ticker)
        df = stock.history(period="max", auto_adjust=False)
        
        # Validate data
        if df.empty:
            return jsonify({"error": f"No data found for ticker {ticker}"}), 404
        
        if not validate_data(df):
            return jsonify({"error": "Insufficient data for analysis"}), 400
        
        # Ensure we have enough data for calculations
        min_required = max(Config.HIGH_INDICATOR_PERIOD, Config.SMA_PERIOD, Config.MONTH_LOOKBACK)
        if len(df) < min_required:
            return jsonify({"error": f"Insufficient historical data. Need at least {min_required} days."}), 400
        
        # Extract price data
        closes = df["Close"].values
        opens = df["Open"].values
        volumes = df["Volume"].values
        dates = df.index.strftime("%Y-%m-%d").tolist()
        
        # Calculate technical indicators
        logger.info("Calculating technical indicators")
        
        # Price-based indicators
        streaks = calculate_streaks(closes)
        demark = calculate_demark(closes)
        
        # RSI calculations
        df["RSI2"] = calculate_rsi(df["Close"], Config.RSI_PERIOD)
        df["RSI5SUM"] = df["RSI2"].rolling(Config.RSI_SUM_PERIOD).sum().round()
        df["RSISUM_BIN"] = df["RSI5SUM"].apply(categorize_rsi_sum)
        
        # Moving averages
        df["SMA200"] = df["Close"].rolling(Config.SMA_PERIOD).mean()
        
        # Current values
        latest_idx = -1
        latest_close = closes[latest_idx]
        
        # Prior period values
        prior_month_idx = -Config.MONTH_LOOKBACK if len(closes) > Config.MONTH_LOOKBACK else 0
        prior_month_close = closes[prior_month_idx]
        
        # Daily return
        if len(closes) > 1:
            daily_return = round(((closes[-1] / closes[-2]) - 1) * 100, 2)
        else:
            daily_return = None
        
        # Trend analysis
        month_trend = "bull" if latest_close > prior_month_close else "bear"
        sma200_value = df["SMA200"].iloc[latest_idx]
        sma200_trend = "bull" if not np.isnan(sma200_value) and latest_close > sma200_value else "bear"
        
        # Calculate seasonality
        logger.info("Calculating seasonality")
        season_avg, season_prof, season_count, date_map = calculate_seasonality(opens, dates)
        
        # Current day number in year
        last_trading = df.index[-1]
        df_year = df[df.index.year == last_trading.year]
        today_daynum = int(df_year.index.get_loc(last_trading)) + 1
        
        # Calculate 99-day indicator signals
        logger.info("Calculating 99-day signals")
        current_phase, signals, stats = calculate_99d_signals_and_stats(closes, dates)
        
        # Build recent history
        history = []
        for i in range(max(0, len(dates) - days), len(dates)):
            rsi2_val = df["RSI2"].iloc[i]
            rsi5sum_val = df["RSI5SUM"].iloc[i]
            
            day_data = {
                "date": dates[i],
                "close": round(float(closes[i]), 2),
                "volume": int(volumes[i]) if not np.isnan(volumes[i]) else 0,
                "daily_return": None,
                "streak": int(streaks[i]),
                "rsi2": int(rsi2_val) if not np.isnan(rsi2_val) else None,
                "rsi_sum_5": int(rsi5sum_val) if not np.isnan(rsi5sum_val) else None,
                "demark": int(demark[i])
            }
            
            # Calculate daily return
            if i > 0:
                day_data["daily_return"] = round(((closes[i] / closes[i-1]) - 1) * 100, 2)
            
            history.append(day_data)
        
        # Reverse to show most recent first
        history.reverse()
        
        # Calculate forward returns analysis
        logger.info("Calculating forward returns")
        
        # By streak
        streak_labels = [categorize_streak(s) for s in streaks]
        forward_by_streak = summarize_grouped_returns(
            forward_returns_grouped(streak_labels, opens)
        )
        
        # By RSI sum
        forward_by_rsi = summarize_grouped_returns(
            forward_returns_grouped(df["RSISUM_BIN"].tolist(), opens)
        )
        
        # By DeMark
        demark_labels = [categorize_demark(d) for d in demark]
        forward_by_demark = summarize_grouped_returns(
            forward_returns_grouped(demark_labels, opens)
        )
        
        # Prepare response
        response_data = {
            "ticker": ticker,
            "today": {
                "date": dates[-1],
                "close": round(float(latest_close), 2),
                "daily_return": daily_return,
                "streak": int(streaks[-1]),
                "rsi2": int(df["RSI2"].iloc[-1]) if not np.isnan(df["RSI2"].iloc[-1]) else None,
                "rsi_sum_5": int(df["RSI5SUM"].iloc[-1]) if not np.isnan(df["RSI5SUM"].iloc[-1]) else None,
                "demark": int(demark[-1]),
                "sma200": round(float(sma200_value), 2) if not np.isnan(sma200_value) else None,
                "prior_month_close": round(float(prior_month_close), 2)
            },
            "trends": {
                "month_trend": month_trend,
                "sma200_trend": sma200_trend,
                "phase_99d": current_phase
            },
            "signals_99d": signals[:50],  # Limit to 50 most recent signals
            "signals_99d_stats": stats,
            "history": history,
            "forward_returns_by_streak": forward_by_streak,
            "forward_returns_by_rsi_sum": forward_by_rsi,
            "forward_returns_by_demark": forward_by_demark,
            "start_date": dates[0],
            "end_date": dates[-1],
            "total_days": len(dates),
            "seasonality": {
                "avg_returns": season_avg,
                "pct_profitable": season_prof,
                "counts": season_count,
                "date_map": date_map,
                "today_daynum": today_daynum
            }
        }
        
        logger.info(f"Successfully processed data for {ticker}")
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error processing request for {ticker}: {str(e)}", exc_info=True)
        return jsonify({
            "error": f"Error processing data: {str(e)}",
            "ticker": ticker
        }), 500

# ================= Health Check Endpoint ===================

@app.route("/health")
def health_check():
    """Simple health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    })

# ================= Run Server ===================

if __name__ == "__main__":
    logger.info("Starting Flask server...")
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False  # Set to False in production
    )
