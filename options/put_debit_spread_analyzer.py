
#!/usr/bin/env python3
"""
Put Debit Spread Analyzer
Analyzes and recommends put debit spreads for portfolio hedging
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional
from scipy.stats import norm
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from utils.yfinance_helper import get_ticker_data
from positions_config import OPEN_CC_POSITIONS, USER_POSITIONS
from options_analytics import calculate_greeks, get_risk_free_rate

def calculate_spread_payoff(stock_price: float, long_strike: float, short_strike: float, 
                            net_debit: float, contracts: int = 1) -> Dict:
    """Calculate payoff profile for put debit spread."""
    # Max profit = (Long Strike - Short Strike - Net Debit) * 100 * Contracts
    max_profit = (long_strike - short_strike - net_debit) * 100 * contracts
    
    # Max loss = Net Debit * 100 * Contracts
    max_loss = net_debit * 100 * contracts
    
    # Breakeven = Long Strike - Net Debit
    breakeven = long_strike - net_debit
    
    # Protection range
    protection_starts = long_strike  # Full protection below long strike
    protection_ends = short_strike   # Protection capped at short strike
    
    # Current value (if stock is in the spread)
    if stock_price <= short_strike:
        current_value = max_profit
    elif stock_price >= long_strike:
        current_value = -max_loss
    else:
        # Intrinsic value between strikes
        current_value = ((long_strike - stock_price) * 100 * contracts) - max_loss
    
    return {
        'Max_Profit': max_profit,
        'Max_Loss': max_loss,
        'Breakeven': breakeven,
        'Protection_Starts': protection_starts,
        'Protection_Ends': protection_ends,
        'Current_Intrinsic_Value': current_value,
        'Risk_Reward_Ratio': max_profit / max_loss if max_loss > 0 else 0
    }

def find_optimal_put_spreads(ticker_symbol: str, stock_price: float, shares: int,
                             min_dte: int = 30, max_dte: int = 180,
                             protection_pct: float = 0.10) -> List[Dict]:
    """
    Find optimal put debit spreads for hedging.
    
    Args:
        ticker_symbol: Stock ticker
        stock_price: Current stock price
        shares: Number of shares to protect
        min_dte: Minimum days to expiration
        max_dte: Maximum days to expiration  
        protection_pct: How far OTM to start protection (default 10%)
    
    Returns:
        List of spread opportunities ranked by quality
    """
    try:
        ticker = get_ticker_data(ticker_symbol)
        if ticker is None:
            return []
        
        expiries = ticker.options
        today = date.today()
        
        spreads = []
        contracts = shares // 100
        
        for expiry_str in expiries:
            expiry_date = datetime.strptime(expiry_str, '%Y-%m-%d').date()
            dte = (expiry_date - today).days
            
            # Filter by DTE range
            if dte < min_dte or dte > max_dte:
                continue
            
            try:
                chain = ticker.option_chain(expiry_str)
                puts = chain.puts
                
                # Filter for liquid options
                puts = puts[(puts['openInterest'] > 10) & (puts['bid'] > 0.01)].copy()
                
                if puts.empty:
                    continue
                
                # Long strike: ~10% OTM (protection level)
                long_strike_target = stock_price * (1 - protection_pct)
                long_put = puts.iloc[(puts['strike'] - long_strike_target).abs().argsort()[:1]]
                
                if long_put.empty:
                    continue
                
                long_strike = long_put.iloc[0]['strike']
                long_ask = long_put.iloc[0]['ask']
                long_iv = long_put.iloc[0]['impliedVolatility']
                long_oi = long_put.iloc[0]['openInterest']
                
                # Find short strikes (5-20% further OTM)
                for short_strike_pct in [0.15, 0.20, 0.25, 0.30]:
                    short_strike_target = stock_price * (1 - short_strike_pct)
                    short_put = puts.iloc[(puts['strike'] - short_strike_target).abs().argsort()[:1]]
                    
                    if short_put.empty:
                        continue
                    
                    short_strike = short_put.iloc[0]['strike']
                    short_bid = short_put.iloc[0]['bid']
                    short_iv = short_put.iloc[0]['impliedVolatility']
                    short_oi = short_put.iloc[0]['openInterest']
                    
                    # Skip if strikes are too close
                    if long_strike - short_strike < 0.5:
                        continue
                    
                    # Calculate net debit (cost)
                    net_debit = long_ask - short_bid
                    
                    # Skip if spread costs more than 75% of width
                    spread_width = long_strike - short_strike
                    if net_debit > spread_width * 0.75:
                        continue
                    
                    # Calculate payoff profile
                    payoff = calculate_spread_payoff(stock_price, long_strike, short_strike, 
                                                     net_debit, contracts)
                    
                    # Calculate Greeks for the spread
                    time_to_expiry = dte / 365.0
                    risk_free_rate = get_risk_free_rate()
                    
                    long_greeks = calculate_greeks(stock_price, long_strike, time_to_expiry,
                                                   risk_free_rate, long_iv, 'put')
                    short_greeks = calculate_greeks(stock_price, short_strike, time_to_expiry,
                                                    risk_free_rate, short_iv, 'put')
                    
                    # Net Greeks (long put - short put)
                    net_delta = long_greeks['Delta'] - short_greeks['Delta']
                    net_gamma = long_greeks['Gamma'] - short_greeks['Gamma']
                    net_theta = long_greeks['Theta'] - short_greeks['Theta']
                    net_vega = long_greeks['Vega'] - short_greeks['Vega']
                    
                    # Calculate quality score
                    # Higher is better
                    risk_reward = payoff['Risk_Reward_Ratio']
                    liquidity_score = min(long_oi + short_oi, 1000) / 1000 * 20
                    efficiency_score = (1 - net_debit/spread_width) * 30  # Lower cost = better
                    protection_score = (long_strike / stock_price) * 20  # Higher protection = better
                    dte_score = min(dte / max_dte, 1.0) * 30  # Longer DTE preferred
                    
                    quality_score = (
                        risk_reward * 0 +  # Don't weight R/R heavily (always capped)
                        liquidity_score +
                        efficiency_score +
                        protection_score +
                        dte_score
                    )
                    
                    # Cost per 1% protection
                    protection_range_pct = (stock_price - short_strike) / stock_price * 100
                    cost_per_pct_protection = (payoff['Max_Loss'] / protection_range_pct) if protection_range_pct > 0 else 999
                    
                    spreads.append({
                        'Ticker': ticker_symbol,
                        'Expiry': expiry_str,
                        'DTE': dte,
                        'Long_Strike': long_strike,
                        'Short_Strike': short_strike,
                        'Spread_Width': spread_width,
                        'Net_Debit': net_debit,
                        'Total_Cost': payoff['Max_Loss'],
                        'Max_Profit': payoff['Max_Profit'],
                        'Max_Loss': payoff['Max_Loss'],
                        'Risk_Reward_Ratio': risk_reward,
                        'Breakeven': payoff['Breakeven'],
                        'Protection_Starts_At': long_strike,
                        'Protection_Ends_At': short_strike,
                        'Protection_Range_%': protection_range_pct,
                        'Cost_Per_1%_Protection': cost_per_pct_protection,
                        'Contracts_Needed': contracts,
                        'Long_OI': int(long_oi),
                        'Short_OI': int(short_oi),
                        'Net_Delta': net_delta * contracts * 100,
                        'Net_Gamma': net_gamma * contracts * 100,
                        'Net_Theta': net_theta * contracts * 100,
                        'Net_Vega': net_vega * contracts * 100,
                        'Quality_Score': quality_score,
                        'Current_Stock_Price': stock_price,
                        'Protection_Below_Current_%': ((stock_price - long_strike) / stock_price * 100)
                    })
                    
            except Exception as e:
                continue
        
        # Sort by quality score
        spreads.sort(key=lambda x: x['Quality_Score'], reverse=True)
        
        return spreads
        
    except Exception as e:
        print(f"Error finding spreads for {ticker_symbol}: {e}")
        return []

def analyze_index_etf_hedges(total_portfolio_value: float, monthly_premium: float) -> List[Dict]:
    """
    Analyze INDEX ETF LEAPS put spreads for portfolio-wide hedging.
    
    Based on 5% allocation strategy for downturn monetization.
    Targets: IWM, QQQ, BITO, TLT for factor diversification.
    
    Args:
        total_portfolio_value: Total portfolio value
        monthly_premium: Monthly premium collected (for 5% allocation)
    
    Returns:
        List of INDEX ETF hedge recommendations
    """
    # INDEX ETF configurations
    INDEX_ETFS = {
        'IWM': {
            'name': 'Russell 2000 (Small Cap)',
            'correlation': 'Small cap proxy (EOSE, OPEN, SKYT-type)',
            'spread_width': 20,
            'target_debit': (2.0, 3.5),
            'long_delta': 0.20,
            'short_delta': 0.08
        },
        'QQQ': {
            'name': 'Nasdaq 100 (Tech)',
            'correlation': 'Tech beta (INTC, SKYT correlation)',
            'spread_width': 20,
            'target_debit': (3.0, 5.0),
            'long_delta': 0.20,
            'short_delta': 0.08
        },
        'BITO': {
            'name': 'Bitcoin Strategy ETF',
            'correlation': 'Crypto beta (BITF hedge)',
            'spread_width': 3,
            'target_debit': (0.4, 0.9),
            'long_delta': 0.20,
            'short_delta': 0.08
        },
        'TLT': {
            'name': '20+ Year Treasury',
            'correlation': 'Rates up = risk off (inverse correlation)',
            'spread_width': 8,
            'target_debit': (0.6, 1.5),
            'long_delta': 0.20,
            'short_delta': 0.08
        }
    }
    
    recommendations = []
    
    print(f"\n{'='*80}")
    print("INDEX ETF LEAPS PUT SPREAD HEDGES (DOWNTURN MONETIZER)")
    print(f"{'='*80}")
    print(f"\n💰 ALLOCATION STRATEGY:")
    print(f"   Monthly Premium: ${monthly_premium:.2f}")
    print(f"   5% Hedge Budget: ${monthly_premium * 0.05:.2f}")
    print(f"   Portfolio Value: ${total_portfolio_value:,.2f}")
    print(f"\n🎯 TARGET: 9-15 Month LEAPS (20Δ long / 5-10Δ short)")
    print(f"   Goal: +50-150% gains on 5-15% pullbacks → HARVEST CASH\n")
    
    for ticker, config in INDEX_ETFS.items():
        try:
            ticker_obj = get_ticker_data(ticker)
            if ticker_obj is None:
                print(f"❌ Could not fetch data for {ticker}")
                continue
            
            stock_price = ticker_obj.history(period="1d")['Close'].iloc[-1]
            expiries = ticker_obj.options
            
            # Find LEAPS (9-15 months out)
            today = date.today()
            leaps_expiries = []
            
            for expiry_str in expiries:
                expiry_date = datetime.strptime(expiry_str, '%Y-%m-%d').date()
                dte = (expiry_date - today).days
                if 270 <= dte <= 450:  # 9-15 months
                    leaps_expiries.append((expiry_str, dte))
            
            if not leaps_expiries:
                print(f"⚠️  {ticker} - No LEAPS expiries found (9-15 months)")
                continue
            
            # Use longest available LEAPS
            best_expiry, dte = max(leaps_expiries, key=lambda x: x[1])
            
            chain = ticker_obj.option_chain(best_expiry)
            puts = chain.puts
            
            # Filter liquid options
            puts = puts[(puts['openInterest'] > 50) & (puts['bid'] > 0.01)].copy()
            
            if puts.empty:
                print(f"⚠️  {ticker} - No liquid LEAPS puts")
                continue
            
            # Find 20 delta long put
            time_to_expiry = dte / 365.0
            risk_free_rate = get_risk_free_rate()
            
            # Calculate deltas for all strikes
            puts['calculated_delta'] = puts.apply(
                lambda row: calculate_greeks(
                    stock_price, row['strike'], time_to_expiry,
                    risk_free_rate, row['impliedVolatility'], 'put'
                )['Delta'],
                axis=1
            )
            
            # Find long strike (~20 delta, which is ~0.20 in absolute value for puts)
            long_put = puts.iloc[(puts['calculated_delta'].abs() - config['long_delta']).abs().argsort()[:1]]
            
            if long_put.empty:
                continue
            
            long_strike = long_put.iloc[0]['strike']
            long_ask = long_put.iloc[0]['ask']
            long_delta = long_put.iloc[0]['calculated_delta']
            long_oi = long_put.iloc[0]['openInterest']
            
            # Find short strike (target width below long strike)
            short_strike_target = long_strike - config['spread_width']
            short_put = puts.iloc[(puts['strike'] - short_strike_target).abs().argsort()[:1]]
            
            if short_put.empty:
                continue
            
            short_strike = short_put.iloc[0]['strike']
            short_bid = short_put.iloc[0]['bid']
            short_delta = short_put.iloc[0]['calculated_delta']
            short_oi = short_put.iloc[0]['openInterest']
            
            # Calculate spread metrics
            spread_width = long_strike - short_strike
            net_debit = long_ask - short_bid
            total_cost = net_debit * 100
            max_profit = (spread_width - net_debit) * 100
            
            # Check if within target debit range
            in_range = config['target_debit'][0] <= net_debit <= config['target_debit'][1]
            
            # Calculate expected payoff on 10% market drop
            expected_value_10pct_drop = spread_width * 0.40 * 100  # Rough estimate: 40% of max
            roi_on_drop = (expected_value_10pct_drop / total_cost - 1) * 100
            
            print(f"\n{'='*80}")
            print(f"{ticker} - {config['name']}")
            print(f"{'='*80}")
            print(f"Current Price: ${stock_price:.2f}")
            print(f"Correlation: {config['correlation']}")
            print(f"\n📅 LEAPS Expiry: {best_expiry} ({dte} days)")
            print(f"\n📊 SPREAD STRUCTURE:")
            print(f"   Long Strike:  ${long_strike:.2f} (Δ={long_delta:.2f}, OI={int(long_oi)})")
            print(f"   Short Strike: ${short_strike:.2f} (Δ={short_delta:.2f}, OI={int(short_oi)})")
            print(f"   Spread Width: ${spread_width:.2f}")
            print(f"\n💰 COST & PAYOFF:")
            print(f"   Net Debit: ${net_debit:.2f}/share")
            print(f"   Total Cost: ${total_cost:.2f} (1 contract)")
            print(f"   Max Profit: ${max_profit:.2f}")
            print(f"   Risk/Reward: {max_profit/total_cost:.2f}:1")
            print(f"\n📈 EXPECTED PERFORMANCE:")
            print(f"   On 10% market drop: ~${expected_value_10pct_drop:.0f} (+{roi_on_drop:.0f}% ROI)")
            print(f"   On 15% market drop: ~${max_profit * 0.70:.0f} (+{(max_profit * 0.70 / total_cost - 1) * 100:.0f}% ROI)")
            
            # Rating
            if in_range and roi_on_drop > 75:
                rating = "🔥 EXCELLENT"
                print(f"\n{rating} - Debit in target range, high convexity")
            elif in_range:
                rating = "✅ GOOD"
                print(f"\n{rating} - Debit in target range")
            else:
                rating = "⚠️ REVIEW"
                print(f"\n{rating} - Debit outside target (${config['target_debit'][0]:.2f}-${config['target_debit'][1]:.2f})")
            
            recommendations.append({
                'Ticker': ticker,
                'Name': config['name'],
                'Correlation': config['correlation'],
                'Expiry': best_expiry,
                'DTE': dte,
                'Long_Strike': long_strike,
                'Short_Strike': short_strike,
                'Spread_Width': spread_width,
                'Net_Debit': net_debit,
                'Total_Cost': total_cost,
                'Max_Profit': max_profit,
                'Risk_Reward': max_profit / total_cost,
                'Expected_10pct_Drop': expected_value_10pct_drop,
                'ROI_10pct_Drop': roi_on_drop,
                'Rating': rating,
                'In_Target_Range': in_range
            })
            
        except Exception as e:
            print(f"❌ Error analyzing {ticker}: {e}")
            continue
    
    return recommendations


def analyze_portfolio_put_spreads():
    """Analyze put debit spreads for entire portfolio."""
    print("="*80)
    print("PUT DEBIT SPREAD HEDGE ANALYZER")
    print("="*80)
    
    # Combine all tickers from positions
    all_tickers = {}
    
    for position in USER_POSITIONS:
        ticker = position['ticker']
        shares = position['shares']
        all_tickers[ticker] = shares
    
    for position in OPEN_CC_POSITIONS:
        ticker = position['ticker']
        contracts = position['contracts']
        shares = contracts * 100
        if ticker in all_tickers:
            continue  # Already counted from USER_POSITIONS
        all_tickers[ticker] = shares
    
    if not all_tickers:
        print("\nNo positions found.")
        return
    
    print(f"\nAnalyzing {len(all_tickers)} tickers for put debit spread opportunities...\n")
    
    all_recommendations = []
    
    for ticker, shares in all_tickers.items():
        print(f"\n{'='*80}")
        print(f"{ticker} - {shares} shares ({shares//100} contracts)")
        print(f"{'='*80}")
        
        try:
            ticker_obj = get_ticker_data(ticker)
            if ticker_obj is None:
                print(f"❌ Could not fetch data for {ticker}")
                continue
            
            stock_price = ticker_obj.history(period="1d")['Close'].iloc[-1]
            print(f"Current Price: ${stock_price:.2f}")
            
            # Find spreads with different time horizons
            print(f"\n🔍 Searching for optimal put debit spreads...")
            
            # Short-term (30-60 days) - gamma hedge
            short_term = find_optimal_put_spreads(ticker, stock_price, shares, 
                                                  min_dte=30, max_dte=60, protection_pct=0.10)
            
            # Medium-term (60-120 days) - balanced
            medium_term = find_optimal_put_spreads(ticker, stock_price, shares,
                                                   min_dte=60, max_dte=120, protection_pct=0.10)
            
            # Long-term (120-180 days) - portfolio insurance
            long_term = find_optimal_put_spreads(ticker, stock_price, shares,
                                                 min_dte=120, max_dte=180, protection_pct=0.10)
            
            # Combine and get best from each category
            all_spreads = {
                'Short-term (30-60 DTE) - Gamma Hedge': short_term[:2],
                'Medium-term (60-120 DTE) - Balanced': medium_term[:2],
                'Long-term (120-180 DTE) - Portfolio Insurance': long_term[:2]
            }
            
            for category, spreads in all_spreads.items():
                if spreads:
                    print(f"\n📊 {category}:")
                    for i, spread in enumerate(spreads, 1):
                        print(f"\n   {i}. {spread['DTE']} DTE ({spread['Expiry']})")
                        print(f"      Long Strike: ${spread['Long_Strike']:.2f} ({spread['Protection_Below_Current_%']:.1f}% below current)")
                        print(f"      Short Strike: ${spread['Short_Strike']:.2f}")
                        print(f"      Spread Width: ${spread['Spread_Width']:.2f}")
                        print(f"\n      💰 COST ANALYSIS:")
                        print(f"         Net Debit: ${spread['Net_Debit']:.2f}/share")
                        print(f"         Total Cost: ${spread['Total_Cost']:.2f} ({spread['Contracts_Needed']} contracts)")
                        print(f"         Cost per 1% Protection: ${spread['Cost_Per_1%_Protection']:.2f}")
                        print(f"\n      📈 PAYOFF:")
                        print(f"         Max Profit: ${spread['Max_Profit']:.2f}")
                        print(f"         Max Loss: ${spread['Max_Loss']:.2f}")
                        print(f"         Risk/Reward: {spread['Risk_Reward_Ratio']:.2f}:1")
                        print(f"         Breakeven: ${spread['Breakeven']:.2f}")
                        print(f"\n      🛡️ PROTECTION:")
                        print(f"         Protects from ${spread['Protection_Starts_At']:.2f} down to ${spread['Protection_Ends_At']:.2f}")
                        print(f"         Protection Range: {spread['Protection_Range_%']:.1f}%")
                        print(f"\n      🎯 GREEKS (Portfolio Impact):")
                        print(f"         Net Delta: {spread['Net_Delta']:.2f} (adds negative delta = hedge)")
                        print(f"         Net Gamma: {spread['Net_Gamma']:.4f} (reduces gamma risk)")
                        print(f"         Net Theta: ${spread['Net_Theta']:.2f}/day (cost of carry)")
                        print(f"         Net Vega: ${spread['Net_Vega']:.2f} (volatility exposure)")
                        print(f"\n      📊 LIQUIDITY:")
                        print(f"         Long OI: {spread['Long_OI']} | Short OI: {spread['Short_OI']}")
                        print(f"         Quality Score: {spread['Quality_Score']:.1f}/100")
                        
                        # Add recommendation
                        if spread['Quality_Score'] > 70:
                            print(f"\n      ✅ EXCELLENT - High quality spread")
                        elif spread['Quality_Score'] > 50:
                            print(f"\n      👍 GOOD - Solid hedging option")
                        else:
                            print(f"\n      ⚠️ FAIR - Consider if no better options")
                        
                        all_recommendations.append(spread)
                else:
                    print(f"\n   ❌ No spreads found for {category}")
        
        except Exception as e:
            print(f"❌ Error analyzing {ticker}: {e}")
            continue
    
    # Summary recommendations
    if all_recommendations:
        print(f"\n{'='*80}")
        print("TOP RECOMMENDATIONS ACROSS ALL POSITIONS")
        print(f"{'='*80}\n")
        
        # Sort by quality score
        all_recommendations.sort(key=lambda x: x['Quality_Score'], reverse=True)
        
        print("🏆 TOP 5 BEST QUALITY SPREADS:\n")
        for i, spread in enumerate(all_recommendations[:5], 1):
            print(f"{i}. {spread['Ticker']} - {spread['DTE']} DTE")
            print(f"   ${spread['Long_Strike']:.2f}/${spread['Short_Strike']:.2f} spread")
            print(f"   Cost: ${spread['Total_Cost']:.2f} | Max Profit: ${spread['Max_Profit']:.2f}")
            print(f"   Quality: {spread['Quality_Score']:.1f}/100")
            print()
        
        # Calculate total portfolio hedge cost
        print(f"\n💡 PORTFOLIO HEDGING STRATEGIES:\n")
        
        # Strategy 1: Long-term insurance
        long_term_recs = [s for s in all_recommendations if s['DTE'] >= 120]
        if long_term_recs:
            total_cost = sum(s['Total_Cost'] for s in long_term_recs[:3])
            print(f"1️⃣ LONG-TERM INSURANCE (120-180 DTE):")
            print(f"   Cost: ${total_cost:.2f} for top 3 positions")
            print(f"   Benefit: Maximum time value, less theta decay")
            print(f"   Use case: Portfolio insurance, set-and-forget protection")
        
        # Strategy 2: Short-term gamma hedge
        short_term_recs = [s for s in all_recommendations if s['DTE'] <= 60]
        if short_term_recs:
            total_cost = sum(s['Total_Cost'] for s in short_term_recs[:3])
            print(f"\n2️⃣ SHORT-TERM GAMMA HEDGE (30-60 DTE):")
            print(f"   Cost: ${total_cost:.2f} for top 3 positions")
            print(f"   Benefit: Cheaper, addresses immediate gamma risk")
            print(f"   Use case: Tactical hedge during high volatility")
        
        # Strategy 3: Ladder approach
        print(f"\n3️⃣ LADDER APPROACH (Mixed DTE):")
        print(f"   Mix short, medium, and long-term spreads")
        print(f"   Benefit: Balanced cost vs. protection")
        print(f"   Use case: Continuous rolling protection")
    
    # INDEX ETF LEAPS HEDGES
    print(f"\n\n")
    
    # Calculate portfolio metrics
    total_portfolio_value = 0
    for ticker, shares in all_tickers.items():
        try:
            ticker_obj = get_ticker_data(ticker)
            if ticker_obj:
                stock_price = ticker_obj.history(period="1d")['Close'].iloc[-1]
                total_portfolio_value += stock_price * shares
        except:
            continue
    
    # Estimate monthly premium (use recent positions as proxy)
    monthly_premium = sum(pos.get('premium', 0) * pos.get('contracts', 0) * 100 
                         for pos in OPEN_CC_POSITIONS)
    if monthly_premium == 0:
        monthly_premium = total_portfolio_value * 0.01  # Assume 1% monthly if no data
    
    # Analyze INDEX ETF hedges
    index_hedges = analyze_index_etf_hedges(total_portfolio_value, monthly_premium)
    
    # Final recommendations
    if index_hedges:
        print(f"\n{'='*80}")
        print("RECOMMENDED INDEX ETF ALLOCATION (5% OF MONTHLY PREMIUM)")
        print(f"{'='*80}\n")
        
        budget = monthly_premium * 0.05
        print(f"💰 Available Budget: ${budget:.2f}\n")
        
        # Filter to excellent/good rated hedges
        top_hedges = [h for h in index_hedges if h['In_Target_Range']]
        
        if not top_hedges:
            top_hedges = index_hedges  # Use all if none in range
        
        allocated = 0
        allocation_plan = []
        
        for hedge in top_hedges:
            if allocated + hedge['Total_Cost'] <= budget:
                allocation_plan.append(hedge)
                allocated += hedge['Total_Cost']
        
        if allocation_plan:
            print(f"✅ SUGGESTED ALLOCATION:\n")
            for i, hedge in enumerate(allocation_plan, 1):
                print(f"{i}. {hedge['Ticker']} ({hedge['Name']})")
                print(f"   {hedge['DTE']} DTE | ${hedge['Long_Strike']:.2f}/${hedge['Short_Strike']:.2f}")
                print(f"   Cost: ${hedge['Total_Cost']:.2f} | Expected on 10% drop: ${hedge['Expected_10pct_Drop']:.0f}")
                print(f"   {hedge['Rating']}")
                print()
            
            print(f"Total Allocated: ${allocated:.2f} / ${budget:.2f}")
            print(f"Remaining Budget: ${budget - allocated:.2f}")
            
            # Exit strategy
            print(f"\n🎯 EXIT STRATEGY:")
            print(f"   • +50-75% profit → Take HALF off, let rest run")
            print(f"   • +100-150% profit → Close and BANK CASH")
            print(f"   • < 6 months DTE and flat → Roll to fresh 12M LEAPS")
            print(f"   • -40-50% decay + low IV → Close and wait for better entry")
            
            print(f"\n💡 INTEGRATION WITH WHEEL:")
            print(f"   • Use hedge profits to:")
            print(f"     1. Pay roll debits on threatened positions")
            print(f"     2. Lower cost basis (buy dips)")
            print(f"     3. Expand CSP collateral (sell more puts)")
        else:
            print(f"⚠️  Budget too small for current INDEX ETF prices")
            print(f"   Consider accumulating 2-3 months of premium before deploying")
    
    print(f"\n{'='*80}")
    print("END OF ANALYSIS")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    analyze_portfolio_put_spreads()

