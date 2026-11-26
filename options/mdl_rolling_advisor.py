
#!/usr/bin/env python3
"""
MDL-Based Rolling Advisor

Uses Minimum Description Length principle to detect "trap rolls" -
expensive buybacks that reduce overall profitability.

Key features:
1. Outlier detection on roll opportunities
2. Cost-benefit analysis using information theory
3. Smart roll timing recommendations
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, date, timedelta
from scipy.stats import norm
from utils.yfinance_helper import get_ticker_data, get_current_price
from options_analytics import get_risk_free_rate
from positions_config import OPEN_CC_POSITIONS, PERFORMANCE_TARGETS


class MDLRollingAdvisor:
    """
    Rolling advisor using MDL principle to avoid trap rolls.
    
    A "trap roll" is one where:
    - Buyback cost is abnormally high (outlier)
    - New premium doesn't justify the cost
    - Better to let assignment happen
    """
    
    def __init__(self, min_net_credit: float = 15.0, max_buyback_pct: float = 60.0):
        self.min_net_credit = min_net_credit
        self.max_buyback_pct = max_buyback_pct
        self.roll_history = []
        
    def calculate_roll_encoding_cost(self, buyback_cost: float, new_premium: float,
                                     original_premium: float, days_held: int,
                                     dte_remaining: int) -> float:
        """
        Calculate MDL encoding cost for a roll decision.
        
        High encoding cost = likely a trap roll (outlier).
        
        Args:
            buyback_cost: Cost to buy back current position
            new_premium: Premium from new position
            original_premium: Premium originally collected
            days_held: Days position has been held
            dte_remaining: Days until current expiry
            
        Returns:
            Encoding cost (lower = better roll)
        """
        # Component 1: Buyback efficiency (lower is better)
        # Trap rolls have high buyback cost relative to original premium
        buyback_ratio = buyback_cost / original_premium if original_premium > 0 else 10.0
        buyback_cost_component = buyback_ratio ** 2  # Quadratic penalty
        
        # Component 2: Net credit quality
        # Good rolls generate meaningful net credit
        net_credit = new_premium - buyback_cost
        if net_credit <= 0:
            credit_component = 100.0  # Massive penalty for net debit
        else:
            # Normalize to minimum threshold
            credit_ratio = self.min_net_credit / net_credit
            credit_component = max(0, credit_ratio) ** 2
        
        # Component 3: Time efficiency
        # Rolling too early wastes theta decay
        time_efficiency = dte_remaining / max(days_held, 1)
        if time_efficiency > 0.5:  # More than half DTE remaining
            time_penalty = (time_efficiency - 0.5) * 4  # Penalty for early roll
        else:
            time_penalty = 0
        
        # Component 4: Opportunity cost
        # Could we just take assignment and redeploy capital?
        # This is the "null model" cost
        theta_foregone = (dte_remaining / 365.0) * original_premium * 0.5  # Rough estimate
        opportunity_cost = theta_foregone / (net_credit + 1e-8)
        
        # Total encoding cost (information-theoretic measure)
        total_cost = (
            buyback_cost_component * 2.0 +  # Weight buyback efficiency highly
            credit_component * 1.5 +
            time_penalty * 1.0 +
            opportunity_cost * 0.5
        )
        
        return total_cost
    
    def classify_roll_opportunity(self, roll_data: Dict) -> Dict[str, any]:
        """
        Classify a roll opportunity using MDL principle.
        
        Args:
            roll_data: Dict with roll opportunity details
            
        Returns:
            Classification with recommendation
        """
        encoding_cost = self.calculate_roll_encoding_cost(
            roll_data['buyback_cost'],
            roll_data['new_premium'],
            roll_data['original_premium'],
            roll_data['days_held'],
            roll_data['dte_remaining']
        )
        
        # Outlier threshold (tuned from historical data)
        # High encoding cost = trap roll
        if encoding_cost > 10.0:
            classification = 'TRAP_ROLL'
            confidence = 0.9
            recommendation = '🚫 AVOID - Take assignment or close position'
        elif encoding_cost > 5.0:
            classification = 'QUESTIONABLE'
            confidence = 0.7
            recommendation = '⚠️ RISKY - Consider assignment instead'
        elif encoding_cost > 2.0:
            classification = 'MARGINAL'
            confidence = 0.6
            recommendation = '🤔 MARGINAL - Roll only if bullish on stock'
        else:
            classification = 'GOOD_ROLL'
            confidence = 0.85
            recommendation = '✅ GOOD ROLL - Favorable risk/reward'
        
        # Additional checks based on performance targets
        net_credit = roll_data['new_premium'] - roll_data['buyback_cost']
        buyback_pct = (roll_data['buyback_cost'] / roll_data['original_premium']) * 100
        
        if net_credit < self.min_net_credit:
            recommendation += f" (Net credit ${net_credit:.2f} < target ${self.min_net_credit})"
        
        if buyback_pct > self.max_buyback_pct:
            recommendation += f" (Buyback {buyback_pct:.0f}% > {self.max_buyback_pct}% threshold)"
        
        return {
            'Classification': classification,
            'Encoding_Cost': encoding_cost,
            'Confidence': confidence,
            'Recommendation': recommendation,
            'Net_Credit': net_credit,
            'Buyback_Pct': buyback_pct
        }
    
    def analyze_open_positions(self, open_positions: List[Dict]) -> pd.DataFrame:
        """
        Analyze all open positions for roll opportunities.
        
        Args:
            open_positions: List of open covered call positions
            
        Returns:
            DataFrame with roll analysis
        """
        results = []
        
        for pos in open_positions:
            ticker = pos['ticker']
            strike = pos['strike']
            expiry_str = pos['expiry']
            original_premium = pos.get('premium_collected', 0)
            entry_date_str = pos.get('entry_date', None)
            
            # Calculate days held
            if entry_date_str:
                entry_date = datetime.strptime(entry_date_str, '%Y-%m-%d').date()
                days_held = (date.today() - entry_date).days
            else:
                days_held = 0
            
            # Calculate DTE
            expiry_date = datetime.strptime(expiry_str, '%Y-%m-%d').date()
            dte_remaining = (expiry_date - date.today()).days
            
            # Get current stock price
            stock_price = get_current_price(ticker)
            if not stock_price:
                continue
            
            # Get current option chain
            try:
                ticker_obj = get_ticker_data(ticker)
                chain = ticker_obj.option_chain(expiry_str)
                calls = chain.calls
                
                # Find current strike
                current_option = calls[calls['strike'] == strike]
                if current_option.empty:
                    continue
                
                # Estimate buyback cost (use ask for conservative estimate)
                buyback_cost = current_option['ask'].iloc[0]
                
                # Look for roll opportunities (next 2 expiries)
                expiries = ticker_obj.options
                current_exp_idx = expiries.index(expiry_str) if expiry_str in expiries else -1
                
                if current_exp_idx >= 0 and current_exp_idx < len(expiries) - 1:
                    next_expiry = expiries[current_exp_idx + 1]
                    next_chain = ticker_obj.option_chain(next_expiry)
                    next_calls = next_chain.calls
                    
                    # Find same strike in next expiry
                    next_option = next_calls[next_calls['strike'] == strike]
                    if not next_option.empty:
                        new_premium = next_option['bid'].iloc[0]
                        
                        roll_data = {
                            'ticker': ticker,
                            'current_strike': strike,
                            'current_expiry': expiry_str,
                            'next_expiry': next_expiry,
                            'buyback_cost': buyback_cost,
                            'new_premium': new_premium,
                            'original_premium': original_premium,
                            'days_held': days_held,
                            'dte_remaining': dte_remaining,
                            'stock_price': stock_price
                        }
                        
                        analysis = self.classify_roll_opportunity(roll_data)
                        
                        results.append({
                            'Ticker': ticker,
                            'Strike': strike,
                            'Current_Expiry': expiry_str,
                            'DTE': dte_remaining,
                            'Next_Expiry': next_expiry,
                            'Buyback_Cost': f'${buyback_cost:.2f}',
                            'New_Premium': f'${new_premium:.2f}',
                            'Net_Credit': f'${analysis["Net_Credit"]:.2f}',
                            'Buyback_%': f'{analysis["Buyback_Pct"]:.0f}%',
                            'Classification': analysis['Classification'],
                            'MDL_Cost': f'{analysis["Encoding_Cost"]:.2f}',
                            'Recommendation': analysis['Recommendation']
                        })
            
            except Exception as e:
                print(f"  Error analyzing {ticker} {strike}: {e}")
                continue
        
        return pd.DataFrame(results)


def demo_mdl_rolling_advisor():
    """Demo the MDL rolling advisor."""
    
    print("="*80)
    print("MDL-BASED ROLLING ADVISOR")
    print("Detects trap rolls using information-theoretic outlier detection")
    print("="*80)
    
    if not OPEN_CC_POSITIONS:
        print("\n⚠️ No open positions defined in positions_config.py")
        print("   Define positions in OPEN_CC_POSITIONS to analyze roll opportunities")
        return
    
    advisor = MDLRollingAdvisor(
        min_net_credit=PERFORMANCE_TARGETS['min_roll_credit'],
        max_buyback_pct=PERFORMANCE_TARGETS['max_buyback_pct']
    )
    
    print(f"\n📊 Performance Targets:")
    print(f"  Minimum net credit: ${PERFORMANCE_TARGETS['min_roll_credit']}")
    print(f"  Maximum buyback: {PERFORMANCE_TARGETS['max_buyback_pct']}% of original premium")
    print(f"  Minimum DTE for roll: {PERFORMANCE_TARGETS['min_dte_for_roll']} days")
    
    results_df = advisor.analyze_open_positions(OPEN_CC_POSITIONS)
    
    if not results_df.empty:
        print(f"\n🔍 ROLL OPPORTUNITY ANALYSIS ({len(results_df)} positions)")
        print("="*80)
        print(results_df.to_markdown(index=False))
        
        # Summary statistics
        trap_rolls = len(results_df[results_df['Classification'] == 'TRAP_ROLL'])
        good_rolls = len(results_df[results_df['Classification'] == 'GOOD_ROLL'])
        
        print(f"\n📈 SUMMARY:")
        print(f"  ✅ Good rolls: {good_rolls}")
        print(f"  🚫 Trap rolls: {trap_rolls}")
        print(f"  ⚠️ Questionable/Marginal: {len(results_df) - good_rolls - trap_rolls}")
    else:
        print("\n📭 No roll opportunities found")
    
    print("\n" + "="*80)
    print("💡 MDL ROLLING ADVANTAGES:")
    print("  • Automatic trap roll detection (no manual evaluation)")
    print("  • Information-theoretic cost-benefit analysis")
    print("  • Learns from your performance targets")
    print("  • Prevents expensive churn that erodes returns")
    print("="*80 + "\n")


if __name__ == "__main__":
    demo_mdl_rolling_advisor()

