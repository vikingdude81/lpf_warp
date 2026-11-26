
"""
Bubble-Aware Covered Call Strategy
Integrates bubble detection with premium-adjusted cost basis
"""

from typing import Dict, List
from bubble_detector import BubbleDetector
import pandas as pd

def calculate_adjusted_cost_basis(positions: List[Dict]) -> pd.DataFrame:
    """Calculate premium-adjusted cost basis for all positions"""
    results = []
    
    for pos in positions:
        ticker = pos['ticker']
        shares = pos['shares']
        cost_basis = pos['cost_basis']
        premiums = pos.get('total_premiums_collected', 0)
        
        # Calculate adjusted cost
        premium_per_share = premiums / shares
        adjusted_cost = cost_basis - premium_per_share
        reduction_pct = (premium_per_share / cost_basis) * 100
        
        results.append({
            'Ticker': ticker,
            'Shares': shares,
            'Original_Cost': cost_basis,
            'Total_Premiums': premiums,
            'Adjusted_Cost': adjusted_cost,
            'Cushion_%': reduction_pct,
            'Cushion_$': premium_per_share
        })
    
    return pd.DataFrame(results)


def generate_bubble_aware_recommendations(positions: List[Dict]) -> Dict:
    """Generate CC strategy recommendations based on bubble risk + cost basis"""
    
    detector = BubbleDetector()
    cost_basis_df = calculate_adjusted_cost_basis(positions)
    
    recommendations = {
        'aggressive_plays': [],  # Low cost, can handle crash
        'defensive_plays': [],   # High cost, vulnerable to crash
        'neutral_plays': []      # Moderate risk
    }
    
    for pos in positions:
        ticker = pos['ticker']
        
        # Get bubble analysis
        bubble_signal = detector.detect_bubble(ticker)
        
        # Get cost basis info
        cost_info = cost_basis_df[cost_basis_df['Ticker'] == ticker].iloc[0]
        
        # Classify strategy
        cushion_pct = cost_info['Cushion_%']
        crash_prob = bubble_signal.crash_probability
        regime = bubble_signal.regime
        
        rec = {
            'ticker': ticker,
            'adjusted_cost': cost_info['Adjusted_Cost'],
            'cushion_%': cushion_pct,
            'bubble_regime': regime,
            'crash_prob': crash_prob * 100,
            'critical_date': bubble_signal.critical_time.strftime('%Y-%m-%d') if bubble_signal.critical_time else 'N/A'
        }
        
        # Decision logic
        if cushion_pct > 30 and regime in ['BUBBLE', 'WARNING']:
            # AGGRESSIVE: High cushion + bubble = opportunity
            rec['strategy'] = '🚀 AGGRESSIVE - Sell ATM/ITM weekly calls'
            rec['dte_target'] = '7-14 days'
            rec['strike_selection'] = 'At-the-money or slightly ITM'
            rec['rationale'] = f'{cushion_pct:.0f}% cushion allows aggressive strikes. High IV = fat premiums. Assignment = profit lock.'
            recommendations['aggressive_plays'].append(rec)
            
        elif cushion_pct < 15 and regime in ['BUBBLE', 'CRITICAL']:
            # DEFENSIVE: Low cushion + bubble = danger
            rec['strategy'] = '🛡️ DEFENSIVE - Far OTM weekly or WAIT'
            rec['dte_target'] = '7 days max'
            rec['strike_selection'] = '15-20% OTM'
            rec['rationale'] = f'Only {cushion_pct:.0f}% cushion. Crash risk {crash_prob*100:.0f}%. Protect capital, avoid assignment.'
            recommendations['defensive_plays'].append(rec)
            
        else:
            # NEUTRAL: Moderate approach
            rec['strategy'] = '⚖️ STANDARD - Normal OTM approach'
            rec['dte_target'] = '14-21 days'
            rec['strike_selection'] = '5-10% OTM'
            rec['rationale'] = f'{cushion_pct:.0f}% cushion with {regime} regime. Standard risk/reward.'
            recommendations['neutral_plays'].append(rec)
    
    return recommendations


if __name__ == '__main__':
    from positions_config import USER_POSITIONS
    
    print("=" * 80)
    print("🎯 BUBBLE-AWARE COVERED CALL STRATEGY")
    print("=" * 80)
    
    # Show adjusted cost basis
    print("\n📊 PREMIUM-ADJUSTED COST BASIS:")
    cost_df = calculate_adjusted_cost_basis(USER_POSITIONS)
    print(cost_df.to_string(index=False))
    
    # Generate recommendations
    print("\n" + "=" * 80)
    print("💡 STRATEGY RECOMMENDATIONS BY RISK PROFILE")
    print("=" * 80)
    
    recs = generate_bubble_aware_recommendations(USER_POSITIONS)
    
    print("\n🚀 AGGRESSIVE PLAYS (High Cushion + Bubble = Opportunity):")
    for rec in recs['aggressive_plays']:
        print(f"\n  {rec['ticker']}: {rec['strategy']}")
        print(f"    Adjusted Cost: ${rec['adjusted_cost']:.2f} | Cushion: {rec['cushion_%']:.1f}%")
        print(f"    Bubble Risk: {rec['crash_prob']:.1f}% | Regime: {rec['bubble_regime']}")
        print(f"    DTE: {rec['dte_target']} | Strike: {rec['strike_selection']}")
        print(f"    💡 {rec['rationale']}")
    
    print("\n🛡️ DEFENSIVE PLAYS (Low Cushion + Bubble = Danger):")
    for rec in recs['defensive_plays']:
        print(f"\n  {rec['ticker']}: {rec['strategy']}")
        print(f"    Adjusted Cost: ${rec['adjusted_cost']:.2f} | Cushion: {rec['cushion_%']:.1f}%")
        print(f"    Bubble Risk: {rec['crash_prob']:.1f}% | Regime: {rec['bubble_regime']}")
        if rec['critical_date'] != 'N/A':
            print(f"    ⚠️ Critical Date: {rec['critical_date']}")
        print(f"    DTE: {rec['dte_target']} | Strike: {rec['strike_selection']}")
        print(f"    💡 {rec['rationale']}")
    
    print("\n⚖️ NEUTRAL PLAYS (Standard Approach):")
    for rec in recs['neutral_plays']:
        print(f"\n  {rec['ticker']}: {rec['strategy']}")
        print(f"    Adjusted Cost: ${rec['adjusted_cost']:.2f} | Cushion: {rec['cushion_%']:.1f}%")
        print(f"    DTE: {rec['dte_target']} | Strike: {rec['strike_selection']}")

