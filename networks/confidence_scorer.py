"""
Confidence Scoring Module

Analyzes cross-layer agreement across MST, Lead-Lag, Active Inference, and Chaos analyses
to assign confidence levels (HIGH/MEDIUM/LOW) to stock recommendations.
"""

import pandas as pd
import numpy as np
from config import Config
from typing import Dict, Tuple
import os

def load_analysis_rankings() -> Dict[str, pd.DataFrame]:
    """Load rankings from all 4 analyses."""
    rankings = {}
    
    try:
        node_metrics = pd.read_csv(f"{Config.MST_DIR}/node_metrics.csv")
        latest_date = node_metrics['date'].max()
        mst_latest = node_metrics[node_metrics['date'] == latest_date].copy()
        mst_latest['mst_rank'] = mst_latest['eigenvector'].rank(ascending=False)
        rankings['mst'] = mst_latest[['ticker', 'eigenvector', 'mst_rank', 'degree']].sort_values('mst_rank')
        print("✓ MST rankings loaded")
    except FileNotFoundError:
        print("⚠ MST rankings not found")
        rankings['mst'] = pd.DataFrame()
    
    try:
        influence = pd.read_csv(f"{Config.LEADLAG_DIR}/influence_scores.csv")
        influence['leadlag_rank'] = influence['influence_score'].rank(ascending=False)
        rankings['leadlag'] = influence[['ticker', 'influence_score', 'leadlag_rank']].sort_values('leadlag_rank')
        print("✓ Lead-Lag rankings loaded")
    except FileNotFoundError:
        print("⚠ Lead-Lag rankings not found")
        rankings['leadlag'] = pd.DataFrame()
    
    try:
        enhanced = pd.read_csv(f"{Config.ACTIVE_DIR}/enhanced_influence_scores.csv")
        enhanced['active_rank'] = enhanced['information_quality'].rank(ascending=False)
        rankings['active'] = enhanced[['ticker', 'information_quality', 'active_rank']].sort_values('active_rank')
        print("✓ Active Inference rankings loaded")
    except FileNotFoundError:
        print("⚠ Active Inference rankings not found")
        rankings['active'] = pd.DataFrame()
    
    try:
        chaos = pd.read_csv(f"{Config.CHAOS_DIR}/chaos_metrics.csv")
        chaos['trending_rank'] = chaos['hurst_exponent'].rank(ascending=False)
        chaos['mean_rev_rank'] = chaos['hurst_exponent'].rank(ascending=True)
        rankings['chaos'] = chaos[['ticker', 'hurst_exponent', 'market_regime', 'trending_rank', 'mean_rev_rank']]
        print("✓ Chaos rankings loaded")
    except FileNotFoundError:
        print("⚠ Chaos rankings not found")
        rankings['chaos'] = pd.DataFrame()
    
    return rankings

def calculate_confidence_scores(rankings: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Calculate confidence scores based on cross-layer agreement.
    
    HIGH: Appears in top 20% of 3+ layers OR top 10% of 2+ layers with strong regime clarity
    MEDIUM: Appears in top 20% of 2 layers OR top 30% of 3+ layers
    LOW: Everything else
    """
    all_tickers = set()
    for df in rankings.values():
        if not df.empty:
            all_tickers.update(df['ticker'].unique())
    
    results = []
    
    for ticker in all_tickers:
        layers_found = 0
        top_tier_count = 0
        convergence_score = 0
        details = []
        
        if not rankings['mst'].empty:
            mst_data = rankings['mst'][rankings['mst']['ticker'] == ticker]
            if not mst_data.empty:
                rank = mst_data.iloc[0]['mst_rank']
                total = len(rankings['mst'])
                percentile = (rank / total) * 100
                if percentile <= 20:
                    top_tier_count += 1
                    convergence_score += (20 - percentile) / 20
                layers_found += 1
                details.append(f"MST: {percentile:.0f}th percentile")
        
        if not rankings['leadlag'].empty:
            ll_data = rankings['leadlag'][rankings['leadlag']['ticker'] == ticker]
            if not ll_data.empty:
                rank = ll_data.iloc[0]['leadlag_rank']
                total = len(rankings['leadlag'])
                percentile = (rank / total) * 100
                if percentile <= 20:
                    top_tier_count += 1
                    convergence_score += (20 - percentile) / 20
                layers_found += 1
                details.append(f"Lead-Lag: {percentile:.0f}th percentile")
        
        if not rankings['active'].empty:
            active_data = rankings['active'][rankings['active']['ticker'] == ticker]
            if not active_data.empty:
                rank = active_data.iloc[0]['active_rank']
                total = len(rankings['active'])
                percentile = (rank / total) * 100
                if percentile <= 20:
                    top_tier_count += 1
                    convergence_score += (20 - percentile) / 20
                layers_found += 1
                details.append(f"Active: {percentile:.0f}th percentile")
        
        chaos_regime = None
        if not rankings['chaos'].empty:
            chaos_data = rankings['chaos'][rankings['chaos']['ticker'] == ticker]
            if not chaos_data.empty:
                chaos_regime = chaos_data.iloc[0]['market_regime']
                trending_rank = chaos_data.iloc[0]['trending_rank']
                mean_rev_rank = chaos_data.iloc[0]['mean_rev_rank']
                total = len(rankings['chaos'])
                
                if chaos_regime == 'Trending':
                    percentile = (trending_rank / total) * 100
                    if percentile <= 20:
                        top_tier_count += 1
                        convergence_score += (20 - percentile) / 20
                    details.append(f"Chaos: Trending {percentile:.0f}th percentile")
                elif chaos_regime == 'Mean-Reverting':
                    percentile = (mean_rev_rank / total) * 100
                    if percentile <= 20:
                        top_tier_count += 1
                        convergence_score += (20 - percentile) / 20
                    details.append(f"Chaos: Mean-Rev {percentile:.0f}th percentile")
                else:
                    details.append(f"Chaos: {chaos_regime}")
                
                layers_found += 1
        
        if top_tier_count >= 3:
            confidence = "HIGH"
        elif top_tier_count == 2 and convergence_score > 1.2:
            confidence = "HIGH"
        elif top_tier_count >= 2:
            confidence = "MEDIUM"
        elif top_tier_count == 1 and convergence_score > 0.8:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
        
        signal_type = None
        if chaos_regime == 'Trending' and top_tier_count >= 2:
            signal_type = "MOMENTUM"
        elif chaos_regime == 'Mean-Reverting' and top_tier_count >= 2:
            signal_type = "CONTRARIAN"
        elif top_tier_count >= 3:
            signal_type = "CONVERGENT"
        elif layers_found >= 3 and top_tier_count == 0:
            signal_type = "DIVERGENT"
        
        results.append({
            'ticker': ticker,
            'confidence': confidence,
            'top_tier_layers': top_tier_count,
            'layers_analyzed': layers_found,
            'convergence_score': round(convergence_score, 3),
            'signal_type': signal_type,
            'chaos_regime': chaos_regime,
            'details': " | ".join(details)
        })
    
    df = pd.DataFrame(results)
    df = df.sort_values(['confidence', 'convergence_score'], ascending=[True, False])
    
    confidence_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
    df['confidence_rank'] = df['confidence'].map(confidence_order)
    df = df.sort_values(['confidence_rank', 'convergence_score'], ascending=[True, False])
    df = df.drop('confidence_rank', axis=1)
    
    return df

def generate_confidence_report(confidence_df: pd.DataFrame) -> str:
    """Generate human-readable confidence report."""
    report = []
    report.append("=" * 70)
    report.append("CONFIDENCE SCORING & UNCERTAINTY QUANTIFICATION")
    report.append("=" * 70)
    report.append("")
    
    high = confidence_df[confidence_df['confidence'] == 'HIGH']
    medium = confidence_df[confidence_df['confidence'] == 'MEDIUM']
    low = confidence_df[confidence_df['confidence'] == 'LOW']
    
    report.append(f"Total Stocks Analyzed: {len(confidence_df)}")
    report.append(f"  HIGH Confidence: {len(high)} stocks ({len(high)/len(confidence_df)*100:.1f}%)")
    report.append(f"  MEDIUM Confidence: {len(medium)} stocks ({len(medium)/len(confidence_df)*100:.1f}%)")
    report.append(f"  LOW Confidence: {len(low)} stocks ({len(low)/len(confidence_df)*100:.1f}%)")
    report.append("")
    
    report.append("=" * 70)
    report.append("🟢 HIGH CONFIDENCE STOCKS (Strong Cross-Layer Agreement)")
    report.append("=" * 70)
    if not high.empty:
        for idx, row in high.head(15).iterrows():
            report.append(f"  {row['ticker']:6s} | Score: {row['convergence_score']:.2f} | {row['top_tier_layers']}/4 layers | {row['signal_type'] or 'N/A'}")
            report.append(f"         {row['details']}")
            report.append("")
    else:
        report.append("  No high confidence stocks found")
        report.append("")
    
    report.append("=" * 70)
    report.append("🟡 MEDIUM CONFIDENCE STOCKS (Partial Agreement)")
    report.append("=" * 70)
    if not medium.empty:
        for idx, row in medium.head(10).iterrows():
            report.append(f"  {row['ticker']:6s} | Score: {row['convergence_score']:.2f} | {row['top_tier_layers']}/4 layers")
            report.append(f"         {row['details']}")
            report.append("")
    else:
        report.append("  No medium confidence stocks found")
        report.append("")
    
    divergent = confidence_df[confidence_df['signal_type'] == 'DIVERGENT']
    if not divergent.empty:
        report.append("=" * 70)
        report.append("⚠️  DIVERGENT SIGNALS (Conflicting Analyses)")
        report.append("=" * 70)
        for idx, row in divergent.head(10).iterrows():
            report.append(f"  {row['ticker']:6s} | Analyzed by {row['layers_analyzed']} layers but NO top-tier rankings")
            report.append(f"         {row['details']}")
            report.append("")
    
    return "\n".join(report)

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("CONFIDENCE SCORING ANALYSIS")
    print("=" * 70)
    
    os.makedirs(Config.SYNTHESIS_DIR, exist_ok=True)
    
    print("\n📊 Loading analysis rankings...")
    rankings = load_analysis_rankings()
    
    print("\n🔍 Calculating confidence scores...")
    confidence_df = calculate_confidence_scores(rankings)
    
    output_file = f"{Config.SYNTHESIS_DIR}/confidence_scores.csv"
    confidence_df.to_csv(output_file, index=False)
    print(f"✓ Saved: {output_file}")
    
    report = generate_confidence_report(confidence_df)
    print("\n" + report)
    
    report_file = f"{Config.SYNTHESIS_DIR}/confidence_report.txt"
    with open(report_file, "w") as f:
        f.write(report)
    print(f"✓ Saved: {report_file}")
    
    print("\n" + "=" * 70)
    print("✅ Confidence scoring complete!")
    print("=" * 70)
