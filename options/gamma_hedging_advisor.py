
#!/usr/bin/env python3
"""
Gamma Risk Hedging Advisor
Analyzes portfolio gamma exposure and recommends specific hedging strategies
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, date
from typing import Dict, List
from positions_config import OPEN_CC_POSITIONS
from analyze_open_positions import analyze_position
from options_analytics import get_risk_free_rate

def calculate_hedge_cost(ticker: str, stock_price: float, hedge_strike: float, expiry: str) -> Dict:
    """Calculate cost of protective put hedge."""
    try:
        ticker_obj = yf.Ticker(ticker)
        chain = ticker_obj.option_chain(expiry)
        puts = chain.puts
        
        matching_put = puts[puts['strike'] == hedge_strike]
        if matching_put.empty:
            return None
        
        put_ask = matching_put.iloc[0]['ask']
        
        return {
            'Strike': hedge_strike,
            'Expiry': expiry,
            'Cost_Per_Share': put_ask,
            'Cost_Per_100_Shares': put_ask * 100
        }
    except:
        return None

def analyze_gamma_hedging_needs():
    """Analyze portfolio and recommend specific hedges."""
    print("="*80)
    print("GAMMA RISK HEDGING ADVISOR")
    print("="*80)
    
    if not OPEN_CC_POSITIONS:
        print("\nNo open positions found.")
        return
    
    print(f"\nAnalyzing {len(OPEN_CC_POSITIONS)} positions for gamma risk...\n")
    
    high_gamma_positions = []
    total_portfolio_gamma = 0
    hedge_recommendations = []
    
    for position in OPEN_CC_POSITIONS:
        analysis = analyze_position(position)
        
        if 'Error' in analysis:
            continue
        
        ticker = position['ticker']
        contracts = position['contracts']
        strike = position['strike']
        expiry = position['expiry']
        
        # Calculate position gamma (short gamma for covered calls)
        position_gamma = -analysis['Gamma'] * contracts * 100
        total_portfolio_gamma += position_gamma
        
        # Calculate gamma risk score
        dte = analysis['DTE']
        gamma_risk_score = abs(position_gamma) * (1 / max(dte/30, 0.1))
        
        position_data = {
            'Ticker': ticker,
            'Contracts': contracts,
            'Strike': strike,
            'Expiry': expiry,
            'DTE': dte,
            'Stock_Price': analysis['Current_Stock_Price'],
            'Position_Gamma': position_gamma,
            'Gamma_Risk_Score': gamma_risk_score,
            'Status': analysis['Status'],
            'Prob_ITM': analysis['Prob_ITM_Finish_SABR']
        }
        
        if abs(position_gamma) > 50 or gamma_risk_score > 30:
            high_gamma_positions.append(position_data)
    
    # Sort by gamma risk score
    high_gamma_positions.sort(key=lambda x: x['Gamma_Risk_Score'], reverse=True)
    
    print(f"📊 PORTFOLIO GAMMA SUMMARY:")
    print(f"   Total Short Gamma: {total_portfolio_gamma:.2f}")
    print(f"   High-Risk Positions: {len(high_gamma_positions)}")
    
    if total_portfolio_gamma < -200:
        print(f"\n   🚨 CRITICAL: Portfolio gamma is dangerously high!")
    elif total_portfolio_gamma < -100:
        print(f"\n   ⚠️  WARNING: Portfolio gamma is elevated")
    else:
        print(f"\n   ✓ Portfolio gamma is manageable")
    
    print(f"\n{'='*80}")
    print("HIGH GAMMA RISK POSITIONS (Prioritized)")
    print(f"{'='*80}\n")
    
    if not high_gamma_positions:
        print("✓ No positions with critical gamma risk\n")
        return
    
    for i, pos in enumerate(high_gamma_positions, 1):
        print(f"\n{i}. {pos['Ticker']} - {pos['Contracts']} contracts @ ${pos['Strike']}")
        print(f"   Stock: ${pos['Stock_Price']:.2f} | DTE: {pos['DTE']} | Status: {pos['Status']}")
        print(f"   Position Gamma: {pos['Position_Gamma']:.2f}")
        print(f"   Gamma Risk Score: {pos['Gamma_Risk_Score']:.1f} {'🔴 HIGH' if pos['Gamma_Risk_Score'] > 50 else '🟡 MODERATE'}")
        print(f"   Probability ITM: {pos['Prob_ITM']*100:.1f}%")
        
        # Generate hedge recommendations
        print(f"\n   💡 RECOMMENDED HEDGES:")
        
        # Strategy 1: Protective Put
        hedge_strike = pos['Stock_Price'] * 0.90  # 10% OTM put
        hedge_strike_rounded = round(hedge_strike * 2) / 2  # Round to nearest $0.50
        
        try:
            ticker_obj = yf.Ticker(pos['Ticker'])
            expiries = ticker_obj.options
            nearest_expiry = next((exp for exp in expiries if exp >= pos['Expiry']), None)
            
            if nearest_expiry:
                hedge_cost = calculate_hedge_cost(pos['Ticker'], pos['Stock_Price'], 
                                                 hedge_strike_rounded, nearest_expiry)
                
                if hedge_cost:
                    total_hedge_cost = hedge_cost['Cost_Per_100_Shares'] * pos['Contracts']
                    print(f"      1️⃣ BUY PROTECTIVE PUT:")
                    print(f"         Strike: ${hedge_cost['Strike']} (10% OTM)")
                    print(f"         Expiry: {hedge_cost['Expiry']}")
                    print(f"         Cost: ${total_hedge_cost:.2f} for {pos['Contracts']} contracts")
                    print(f"         Effect: Creates positive gamma, caps downside at ${hedge_cost['Strike']}")
        except Exception as e:
            print(f"      1️⃣ BUY PROTECTIVE PUT: Unable to calculate (market data unavailable)")
        
        # Strategy 2: Roll Down
        if pos['Status'] in ['NEAR-ITM', 'ITM']:
            new_strike = pos['Stock_Price'] * 0.95
            new_strike_rounded = round(new_strike * 2) / 2
            print(f"\n      2️⃣ ROLL DOWN STRIKE:")
            print(f"         Close current ${pos['Strike']} strike")
            print(f"         Open new ${new_strike_rounded} strike (5% OTM)")
            print(f"         Effect: Reduces gamma risk, moves to lower-gamma zone")
        
        # Strategy 3: Close Position
        if pos['Gamma_Risk_Score'] > 100:
            print(f"\n      3️⃣ CLOSE POSITION (RECOMMENDED):")
            print(f"         Risk Score too high ({pos['Gamma_Risk_Score']:.1f})")
            print(f"         Close all {pos['Contracts']} contracts immediately")
            print(f"         Effect: Eliminates {pos['Position_Gamma']:.2f} gamma exposure")
        
        # Strategy 4: Reduce Size
        if pos['Contracts'] > 1:
            reduce_by = max(1, pos['Contracts'] // 2)
            remaining_gamma = pos['Position_Gamma'] * (pos['Contracts'] - reduce_by) / pos['Contracts']
            print(f"\n      4️⃣ REDUCE POSITION SIZE:")
            print(f"         Close {reduce_by} of {pos['Contracts']} contracts")
            print(f"         Remaining gamma: {remaining_gamma:.2f} (from {pos['Position_Gamma']:.2f})")
    
    # Overall portfolio hedge
    print(f"\n{'='*80}")
    print("PORTFOLIO-LEVEL HEDGE OPTIONS")
    print(f"{'='*80}\n")
    
    print("1️⃣ SYSTEMATIC APPROACH (Recommended):")
    print("   • Close or roll positions with Gamma Risk Score > 50")
    print("   • Buy protective puts on largest positions")
    print("   • Reduce overall contract count by 30-50%")
    print(f"   • Target portfolio gamma: -100 to -50 (currently {total_portfolio_gamma:.2f})")
    
    print("\n2️⃣ COST-EFFECTIVE APPROACH:")
    print("   • Close 2-3 highest gamma positions immediately")
    print("   • Roll NEAR-ITM positions to further OTM strikes")
    print("   • Accept some gamma risk on low-risk OTM positions")
    
    print("\n3️⃣ MAXIMUM PROTECTION (Expensive):")
    print("   • Buy protective puts on ALL positions")
    print("   • Convert to protective collars (sell calls + buy puts)")
    print("   • Eliminates gamma risk but reduces profit potential")

if __name__ == "__main__":
    analyze_gamma_hedging_needs()

