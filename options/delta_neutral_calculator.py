
#!/usr/bin/env python3
"""
Delta Neutral Calculator
Calculates exact number of put debit spreads needed to achieve delta neutrality
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, date
from typing import Dict, List, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from utils.yfinance_helper import get_ticker_data
from positions_config import OPEN_CC_POSITIONS, USER_POSITIONS
from options_analytics import calculate_greeks, get_risk_free_rate

def calculate_position_delta(position: Dict) -> Optional[Dict]:
    """Calculate current delta for a covered call position."""
    try:
        ticker = position['ticker']
        contracts = position['contracts']
        strike = position['strike']
        expiry = position['expiry']
        shares = contracts * 100
        
        ticker_obj = get_ticker_data(ticker)
        if ticker_obj is None:
            return None
        
        stock_price = ticker_obj.history(period="1d")['Close'].iloc[-1]
        
        # Calculate DTE
        expiry_date = datetime.strptime(expiry, '%Y-%m-%d').date()
        dte = (expiry_date - date.today()).days
        time_to_expiry = dte / 365.0
        
        # Get IV from option chain
        try:
            chain = ticker_obj.option_chain(expiry)
            calls = chain.calls
            matching = calls[calls['strike'] == strike]
            
            if matching.empty:
                return None
            
            iv = matching.iloc[0]['impliedVolatility']
        except:
            return None
        
        # Calculate Greeks
        risk_free_rate = get_risk_free_rate()
        greeks = calculate_greeks(stock_price, strike, time_to_expiry, 
                                  risk_free_rate, iv, 'call')
        
        # Delta calculation for covered call:
        # Long stock: +100 delta per contract
        # Short call: -delta * 100 per contract
        stock_delta = shares  # +100 per contract
        option_delta = -greeks['Delta'] * 100 * contracts  # Negative for short
        net_delta = stock_delta + option_delta
        
        return {
            'Ticker': ticker,
            'Contracts': contracts,
            'Shares': shares,
            'Strike': strike,
            'Stock_Price': stock_price,
            'Stock_Delta': stock_delta,
            'Option_Delta': option_delta,
            'Net_Delta': net_delta,
            'Call_Greek_Delta': greeks['Delta'],
            'DTE': dte
        }
    
    except Exception as e:
        print(f"Error calculating delta for {position.get('ticker', 'Unknown')}: {e}")
        return None

def find_hedge_spreads(ticker: str, stock_price: float, shares: int) -> List[Dict]:
    """Find available put debit spreads for hedging."""
    try:
        ticker_obj = get_ticker_data(ticker)
        if ticker_obj is None:
            return []
        
        expiries = ticker_obj.options
        today = date.today()
        
        spreads = []
        
        # Look at first 3 expiries
        for expiry_str in expiries[:3]:
            expiry_date = datetime.strptime(expiry_str, '%Y-%m-%d').date()
            dte = (expiry_date - today).days
            
            if dte < 30:
                continue
            
            try:
                chain = ticker_obj.option_chain(expiry_str)
                puts = chain.puts
                
                # Filter for liquid options
                puts = puts[(puts['openInterest'] > 10) & (puts['bid'] > 0.01)].copy()
                
                if puts.empty:
                    continue
                
                # Find ~10% OTM put (long strike)
                long_strike_target = stock_price * 0.90
                long_put = puts.iloc[(puts['strike'] - long_strike_target).abs().argsort()[:1]]
                
                if long_put.empty:
                    continue
                
                long_strike = long_put.iloc[0]['strike']
                long_ask = long_put.iloc[0]['ask']
                long_iv = long_put.iloc[0]['impliedVolatility']
                
                # Find ~20% OTM put (short strike)
                short_strike_target = stock_price * 0.80
                short_put = puts.iloc[(puts['strike'] - short_strike_target).abs().argsort()[:1]]
                
                if short_put.empty:
                    continue
                
                short_strike = short_put.iloc[0]['strike']
                short_bid = short_put.iloc[0]['bid']
                short_iv = short_put.iloc[0]['impliedVolatility']
                
                # Calculate spread delta
                time_to_expiry = dte / 365.0
                risk_free_rate = get_risk_free_rate()
                
                long_greeks = calculate_greeks(stock_price, long_strike, time_to_expiry,
                                               risk_free_rate, long_iv, 'put')
                short_greeks = calculate_greeks(stock_price, short_strike, time_to_expiry,
                                                risk_free_rate, short_iv, 'put')
                
                # Net delta per spread (negative for put spreads)
                spread_delta = (long_greeks['Delta'] - short_greeks['Delta']) * 100
                
                # Cost
                net_debit = long_ask - short_bid
                
                spreads.append({
                    'Expiry': expiry_str,
                    'DTE': dte,
                    'Long_Strike': long_strike,
                    'Short_Strike': short_strike,
                    'Spread_Delta': spread_delta,
                    'Cost_Per_Spread': net_debit * 100,
                    'Net_Debit': net_debit
                })
                
            except Exception as e:
                continue
        
        return spreads
        
    except Exception as e:
        print(f"Error finding spreads for {ticker}: {e}")
        return []

def calculate_delta_neutral_scenarios():
    """Calculate how many spreads needed for different delta neutrality levels."""
    print("="*80)
    print("DELTA NEUTRAL HEDGING CALCULATOR")
    print("="*80)
    
    # Calculate current portfolio delta
    print("\n📊 CURRENT PORTFOLIO DELTA:\n")
    
    all_positions = []
    total_net_delta = 0
    
    for position in OPEN_CC_POSITIONS:
        delta_info = calculate_position_delta(position)
        if delta_info:
            all_positions.append(delta_info)
            total_net_delta += delta_info['Net_Delta']
            
            print(f"{delta_info['Ticker']} ({delta_info['Contracts']} contracts @ ${delta_info['Strike']}):")
            print(f"  Stock Delta: +{delta_info['Stock_Delta']:.0f}")
            print(f"  Option Delta: {delta_info['Option_Delta']:.2f}")
            print(f"  Net Delta: {delta_info['Net_Delta']:.2f}")
            print()
    
    if not all_positions:
        print("No positions found.")
        return
    
    print(f"{'='*80}")
    print(f"TOTAL PORTFOLIO NET DELTA: {total_net_delta:.2f}")
    print(f"{'='*80}\n")
    
    # Determine portfolio bias
    if total_net_delta > 50:
        bias = "BULLISH (positive delta - benefits from upside)"
    elif total_net_delta < -50:
        bias = "BEARISH (negative delta - benefits from downside)"
    else:
        bias = "NEUTRAL (minimal directional exposure)"
    
    print(f"Current Portfolio Bias: {bias}\n")
    
    # Calculate hedging scenarios for each position
    print("="*80)
    print("DELTA NEUTRAL HEDGING SCENARIOS")
    print("="*80)
    
    for delta_info in all_positions:
        ticker = delta_info['Ticker']
        net_delta = delta_info['Net_Delta']
        stock_price = delta_info['Stock_Price']
        shares = delta_info['Shares']
        
        print(f"\n{ticker} - Current Net Delta: {net_delta:.2f}")
        print("-"*80)
        
        # Find available spreads
        spreads = find_hedge_spreads(ticker, stock_price, shares)
        
        if not spreads:
            print(f"❌ No suitable put spreads found for {ticker}\n")
            continue
        
        # Use the best spread (longest DTE for stability)
        best_spread = max(spreads, key=lambda x: x['DTE'])
        spread_delta = best_spread['Spread_Delta']
        
        print(f"\nBest Hedge: {best_spread['DTE']} DTE Put Spread")
        print(f"  Strikes: ${best_spread['Long_Strike']:.2f} / ${best_spread['Short_Strike']:.2f}")
        print(f"  Delta per spread: {spread_delta:.2f}")
        print(f"  Cost per spread: ${best_spread['Cost_Per_Spread']:.2f}")
        
        # Calculate scenarios
        scenarios = [
            ("100% DELTA NEUTRAL", 0.0, 1.00),
            ("75% DELTA NEUTRAL", 0.25, 0.75),
            ("50% DELTA NEUTRAL", 0.50, 0.50),
            ("25% DELTA NEUTRAL", 0.75, 0.25),
        ]
        
        print(f"\n{'Scenario':<25} {'Spreads Needed':<15} {'Total Cost':<15} {'Final Delta':<15} {'Remaining Bias':<20}")
        print("-"*100)
        
        for scenario_name, keep_pct, hedge_pct in scenarios:
            # Target delta after hedging
            target_delta = net_delta * keep_pct
            
            # Delta we need to offset
            delta_to_offset = net_delta - target_delta
            
            # Number of spreads needed (negative delta from spreads offsets positive delta)
            if spread_delta != 0:
                spreads_needed = -delta_to_offset / spread_delta
                spreads_needed = max(0, spreads_needed)  # Can't be negative
                spreads_needed_rounded = round(spreads_needed)
                
                # Actual delta after hedging
                actual_hedge_delta = spreads_needed_rounded * spread_delta
                final_delta = net_delta + actual_hedge_delta
                
                # Total cost
                total_cost = spreads_needed_rounded * best_spread['Cost_Per_Spread']
                
                # Determine bias after hedge
                if abs(final_delta) < 10:
                    bias_text = "✓ Effectively neutral"
                elif final_delta > 0:
                    bias_text = f"Still +{final_delta:.0f} bullish"
                else:
                    bias_text = f"Still {final_delta:.0f} bearish"
                
                print(f"{scenario_name:<25} {spreads_needed_rounded:<15} ${total_cost:<14.2f} {final_delta:<15.2f} {bias_text:<20}")
        
        print()
    
    # Portfolio-wide recommendation
    print("\n" + "="*80)
    print("💡 PORTFOLIO-WIDE DELTA NEUTRAL STRATEGY")
    print("="*80)
    
    if abs(total_net_delta) < 50:
        print("\n✓ Your portfolio is already relatively delta neutral.")
        print("  No immediate hedging required unless you want tighter neutrality.")
    elif total_net_delta > 100:
        print(f"\n⚠️ Portfolio is STRONGLY BULLISH (delta = +{total_net_delta:.0f})")
        print("  Recommendations:")
        print("  1. Add put spreads to reduce directional exposure")
        print("  2. Aim for 50% delta neutral to keep some upside exposure")
        print("  3. Consider scaling into hedges over time (not all at once)")
    elif total_net_delta < -100:
        print(f"\n⚠️ Portfolio is STRONGLY BEARISH (delta = {total_net_delta:.0f})")
        print("  Recommendations:")
        print("  1. Close some short calls or roll to higher strikes")
        print("  2. Add call spreads (not recommended for covered calls)")
        print("  3. Reduce position sizes")
    
    print("\n🎯 DELTA NEUTRAL PHILOSOPHY:")
    print("  • 100% Neutral = No directional edge, profit from theta/volatility only")
    print("  • 50% Neutral = Keep some bullish bias while reducing risk")
    print("  • 25% Neutral = Light hedge for extreme moves only")
    print("\n  For covered calls, most traders prefer 25-50% delta neutral")
    print("  to maintain upside participation while hedging tail risk.\n")

if __name__ == "__main__":
    calculate_delta_neutral_scenarios()

