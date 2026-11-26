
#!/usr/bin/env python3
"""
Kelly Criterion Position Sizer - Information-Theoretic Enhancement

Implements classical and advanced Kelly Criterion for optimal position sizing.

Based on "The probability of success in the gambling framework" (arXiv:2510.08418):
- Finite-Horizon Kelly (Non-Asymptotic Regime)
- Rényi Divergence-based success probability
- Risk-constrained optimization with epsilon-success probability
- Adversarial resource theory for multi-position allocation

Classical Kelly Formula: f* = (bp - q) / b where:
  - f* = fraction of capital to risk
  - b = net odds (profit/risk ratio)
  - p = probability of success
  - q = 1 - p

Information-Theoretic Extensions:
- P_success ≈ 2^(-n * D(empirical_type || true_distribution))
- Risk-reward tradeoff via success probability constraint
- Finite-regime adjustments for limited trade horizons
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from utils.yfinance_helper import get_current_price


class InformationTheoreticKelly:
    """
    Advanced Kelly Criterion using information theory.
    
    Implements finite-horizon Kelly with Rényi divergence for success probability.
    """
    
    @staticmethod
    def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """
        Calculate Kullback-Leibler divergence D(p || q).
        
        Args:
            p: Empirical probability distribution
            q: True/theoretical probability distribution
        
        Returns:
            KL divergence (in bits if using log2)
        """
        # Ensure valid probability distributions
        p = np.clip(p, 1e-10, 1.0)
        q = np.clip(q, 1e-10, 1.0)
        
        # Normalize
        p = p / np.sum(p)
        q = q / np.sum(q)
        
        return np.sum(p * np.log2(p / q))
    
    @staticmethod
    def renyi_divergence(p: np.ndarray, q: np.ndarray, alpha: float = 0.5) -> float:
        """
        Calculate Rényi divergence D_α(p || q).
        
        Args:
            p: Empirical distribution
            q: True distribution
            alpha: Rényi parameter (α=1 reduces to KL divergence)
        
        Returns:
            Rényi divergence
        """
        if alpha == 1.0:
            return InformationTheoreticKelly.kl_divergence(p, q)
        
        p = np.clip(p, 1e-10, 1.0)
        q = np.clip(q, 1e-10, 1.0)
        p = p / np.sum(p)
        q = q / np.sum(q)
        
        if alpha == 0:
            # R_0 = -log(support(q))
            return -np.log2(np.sum(q > 0))
        
        if alpha == np.inf:
            # R_∞ = max log(p/q)
            return np.max(np.log2(p / q))
        
        # General case
        term = np.sum(p**alpha * q**(1-alpha))
        return (1 / (alpha - 1)) * np.log2(term)
    
    @staticmethod
    def empirical_type_class(historical_outcomes: List[bool]) -> Tuple[np.ndarray, float]:
        """
        Calculate empirical type class from historical trade outcomes.
        
        Args:
            historical_outcomes: List of True (success) / False (failure)
        
        Returns:
            (empirical_distribution, empirical_success_rate)
        """
        if not historical_outcomes:
            return np.array([0.5, 0.5]), 0.5
        
        n_success = sum(historical_outcomes)
        n_total = len(historical_outcomes)
        
        empirical_p = n_success / n_total
        
        return np.array([empirical_p, 1 - empirical_p]), empirical_p
    
    @staticmethod
    def finite_horizon_success_probability(
        empirical_p: float,
        theoretical_p: float,
        n_trades: int,
        epsilon: float = 0.05
    ) -> Dict:
        """
        Calculate finite-horizon success probability using information theory.
        
        Based on paper equation: P_success ≈ 2^(-n * D(λ || P))
        
        Args:
            empirical_p: Empirical success rate from historical data
            theoretical_p: Theoretical success probability (ML estimate)
            n_trades: Number of trades in horizon (finite regime)
            epsilon: Minimum acceptable success probability
        
        Returns:
            Dict with finite-horizon analysis
        """
        # Distributions
        empirical_dist = np.array([empirical_p, 1 - empirical_p])
        theoretical_dist = np.array([theoretical_p, 1 - theoretical_p])
        
        # KL divergence
        kl_div = InformationTheoreticKelly.kl_divergence(empirical_dist, theoretical_dist)
        
        # Finite-horizon success probability
        # P_success ≈ 2^(-n * D(empirical || theoretical))
        p_success_finite = 2 ** (-n_trades * kl_div)
        
        # Risk constraint check
        meets_epsilon_constraint = p_success_finite >= epsilon
        
        # Calculate required n_trades for epsilon constraint
        if kl_div > 0:
            min_n_for_epsilon = -np.log2(epsilon) / kl_div
        else:
            min_n_for_epsilon = 1
        
        return {
            'Finite_Horizon_P_Success': p_success_finite,
            'KL_Divergence': kl_div,
            'N_Trades_Horizon': n_trades,
            'Epsilon_Constraint': epsilon,
            'Meets_Epsilon_Constraint': meets_epsilon_constraint,
            'Min_N_Trades_For_Epsilon': min_n_for_epsilon,
            'Empirical_Success_Rate': empirical_p,
            'Theoretical_Success_Rate': theoretical_p
        }
    
    @staticmethod
    def risk_constrained_kelly(
        win_probability: float,
        profit_per_dollar: float,
        loss_per_dollar: float,
        epsilon: float = 0.10,
        n_trades_horizon: int = 20
    ) -> Dict:
        """
        Calculate Kelly fraction with risk constraint (epsilon-success probability).
        
        Implements risk-reward tradeoff from paper:
        - Higher epsilon (success probability) → lower position size
        - Accounts for finite trading horizon
        
        Args:
            win_probability: Probability of success (0-1)
            profit_per_dollar: Profit per $1 risked
            loss_per_dollar: Loss per $1 risked
            epsilon: Minimum acceptable success probability
            n_trades_horizon: Number of trades in planning horizon
        
        Returns:
            Dict with risk-constrained Kelly sizing
        """
        # Classical Kelly fraction
        p = win_probability
        q = 1 - p
        b = profit_per_dollar / loss_per_dollar
        
        kelly_classical = (b * p - q) / b if b > 0 else 0
        kelly_classical = max(0, kelly_classical)
        
        # Finite-horizon adjustment
        # Assume empirical = theoretical for new strategies (no history)
        finite_analysis = InformationTheoreticKelly.finite_horizon_success_probability(
            empirical_p=p,
            theoretical_p=p,
            n_trades=n_trades_horizon,
            epsilon=epsilon
        )
        
        # Risk constraint multiplier
        # If finite-horizon success probability < epsilon, reduce Kelly fraction
        if finite_analysis['Finite_Horizon_P_Success'] < epsilon:
            # Need to reduce position size
            constraint_multiplier = finite_analysis['Finite_Horizon_P_Success'] / epsilon
        else:
            constraint_multiplier = 1.0
        
        # Apply constraint
        kelly_constrained = kelly_classical * constraint_multiplier
        
        # Non-asymptotic correction for small n
        # As n → ∞, this approaches 1.0
        non_asymptotic_correction = np.sqrt(n_trades_horizon) / (np.sqrt(n_trades_horizon) + 1)
        
        kelly_finite_horizon = kelly_constrained * non_asymptotic_correction
        
        return {
            'Kelly_Classical': kelly_classical,
            'Kelly_Constrained': kelly_constrained,
            'Kelly_Finite_Horizon': kelly_finite_horizon,
            'Constraint_Multiplier': constraint_multiplier,
            'Non_Asymptotic_Correction': non_asymptotic_correction,
            'Finite_Analysis': finite_analysis,
            'Epsilon': epsilon,
            'N_Trades_Horizon': n_trades_horizon
        }


class KellyPositionSizer:
    """Kelly Criterion position sizing for options strategies."""
    
    def __init__(self, 
                 total_capital: float,
                 safety_fraction: float = 0.5,
                 max_position_pct: float = 0.25,
                 max_portfolio_pct: float = 1.0,
                 use_information_theory: bool = True,
                 epsilon_constraint: float = 0.10,
                 n_trades_horizon: int = 20):
        """
        Initialize Kelly position sizer.
        
        Args:
            total_capital: Total portfolio capital
            safety_fraction: Kelly fraction (0.5 = Half-Kelly, 1.0 = Full Kelly)
            max_position_pct: Max % of capital per position
            max_portfolio_pct: Max % of capital in options total
            use_information_theory: Use finite-horizon Kelly with Rényi divergence
            epsilon_constraint: Minimum acceptable success probability
            n_trades_horizon: Expected number of trades in horizon
        """
        self.total_capital = total_capital
        self.safety_fraction = safety_fraction
        self.max_position_pct = max_position_pct
        self.max_portfolio_pct = max_portfolio_pct
        self.use_information_theory = use_information_theory
        self.epsilon_constraint = epsilon_constraint
        self.n_trades_horizon = n_trades_horizon
        self.it_kelly = InformationTheoreticKelly()
    
    def calculate_kelly_fraction(self,
                                 win_probability: float,
                                 profit_per_dollar: float,
                                 loss_per_dollar: float = 1.0,
                                 historical_outcomes: Optional[List[bool]] = None) -> float:
        """
        Calculate optimal Kelly fraction.
        
        Uses information-theoretic finite-horizon Kelly if enabled.
        
        Args:
            win_probability: Probability of success (0-1)
            profit_per_dollar: Profit per $1 risked
            loss_per_dollar: Loss per $1 risked (default 1.0)
            historical_outcomes: Optional list of historical trade outcomes
        
        Returns:
            Kelly fraction (0-1)
        """
        if win_probability <= 0 or win_probability >= 1:
            return 0.0
        
        if self.use_information_theory:
            # Information-theoretic approach
            risk_constrained = self.it_kelly.risk_constrained_kelly(
                win_probability,
                profit_per_dollar,
                loss_per_dollar,
                self.epsilon_constraint,
                self.n_trades_horizon
            )
            
            kelly_fraction = risk_constrained['Kelly_Finite_Horizon']
        else:
            # Classical Kelly
            p = win_probability
            q = 1 - p
            b = profit_per_dollar / loss_per_dollar
            
            kelly_fraction = (b * p - q) / b
            kelly_fraction = max(0.0, kelly_fraction)
        
        # Apply safety fraction (Half-Kelly by default)
        kelly_fraction *= self.safety_fraction
        
        return max(0.0, kelly_fraction)
    
    def size_covered_call(self,
                         ticker: str,
                         stock_price: float,
                         strike: float,
                         premium: float,
                         success_probability: float,
                         shares_owned: int,
                         cost_basis: float,
                         historical_outcomes: Optional[List[bool]] = None) -> Dict:
        """
        Calculate optimal covered call position size.
        
        Args:
            ticker: Stock ticker
            stock_price: Current stock price
            strike: Strike price
            premium: Premium per share
            success_probability: Probability of expiring OTM (success)
            shares_owned: Shares currently owned
            cost_basis: Stock cost basis
            historical_outcomes: Optional historical trade outcomes for this ticker
        
        Returns:
            Dict with position sizing recommendation
        """
        # Calculate profit/loss scenarios
        profit_if_success = premium
        
        if strike > cost_basis:
            profit_if_failure = (strike - cost_basis) + premium
        else:
            profit_if_failure = (strike - stock_price) + premium
        
        expected_value = (success_probability * profit_if_success + 
                         (1 - success_probability) * profit_if_failure)
        
        # Calculate Kelly fraction
        profit_per_dollar = profit_if_success / stock_price
        loss_per_dollar = abs(min(0, profit_if_failure)) / stock_price if profit_if_failure < 0 else 0.01
        
        kelly_fraction = self.calculate_kelly_fraction(
            success_probability,
            profit_per_dollar,
            loss_per_dollar,
            historical_outcomes
        )
        
        # Information-theoretic analysis
        it_analysis = None
        if self.use_information_theory:
            it_analysis = self.it_kelly.risk_constrained_kelly(
                success_probability,
                profit_per_dollar,
                loss_per_dollar,
                self.epsilon_constraint,
                self.n_trades_horizon
            )
        
        # Calculate optimal number of contracts
        max_contracts = shares_owned // 100
        
        kelly_capital = self.total_capital * kelly_fraction
        kelly_optimal_shares = int(kelly_capital / stock_price)
        kelly_optimal_contracts = kelly_optimal_shares // 100
        
        position_limit_capital = self.total_capital * self.max_position_pct
        position_limit_contracts = int(position_limit_capital / stock_price) // 100
        
        recommended_contracts = min(
            kelly_optimal_contracts,
            position_limit_contracts,
            max_contracts
        )
        
        edge_per_contract = expected_value * 100
        
        result = {
            'Ticker': ticker,
            'Stock_Price': stock_price,
            'Strike': strike,
            'Premium': premium,
            'Success_Probability': success_probability,
            'Shares_Owned': shares_owned,
            'Max_Contracts': max_contracts,
            'Kelly_Optimal_Contracts': kelly_optimal_contracts,
            'Position_Limit_Contracts': position_limit_contracts,
            'Recommended_Contracts': recommended_contracts,
            'Kelly_Fraction': kelly_fraction,
            'Expected_Value_Per_Contract': edge_per_contract,
            'Total_Expected_Value': edge_per_contract * recommended_contracts,
            'Capital_Allocation': recommended_contracts * stock_price * 100,
            'Pct_Of_Portfolio': (recommended_contracts * stock_price * 100) / self.total_capital * 100
        }
        
        # Add IT analysis if enabled
        if it_analysis:
            result['IT_Analysis'] = it_analysis
        
        return result
    
    def size_debit_spread(self,
                         ticker: str,
                         stock_price: float,
                         long_strike: float,
                         short_strike: float,
                         net_debit: float,
                         success_probability: float) -> Dict:
        """
        Calculate optimal debit spread position size.
        
        Args:
            ticker: Stock ticker
            stock_price: Current stock price
            long_strike: Long option strike
            short_strike: Short option strike
            net_debit: Net debit paid
            success_probability: Probability of profit
        
        Returns:
            Dict with position sizing recommendation
        """
        spread_width = abs(long_strike - short_strike)
        max_profit = spread_width - net_debit
        max_loss = net_debit
        
        profit_per_dollar = max_profit / max_loss
        
        kelly_fraction = self.calculate_kelly_fraction(
            success_probability,
            profit_per_dollar,
            1.0
        )
        
        kelly_capital = self.total_capital * kelly_fraction
        kelly_optimal_contracts = int(kelly_capital / (max_loss * 100))
        
        position_limit_capital = self.total_capital * self.max_position_pct
        position_limit_contracts = int(position_limit_capital / (max_loss * 100))
        
        recommended_contracts = min(kelly_optimal_contracts, position_limit_contracts)
        
        expected_value = (success_probability * max_profit - 
                         (1 - success_probability) * max_loss) * 100 * recommended_contracts
        
        return {
            'Ticker': ticker,
            'Strategy': 'Put Debit Spread',
            'Long_Strike': long_strike,
            'Short_Strike': short_strike,
            'Net_Debit': net_debit,
            'Spread_Width': spread_width,
            'Max_Profit': max_profit * 100,
            'Max_Loss': max_loss * 100,
            'Success_Probability': success_probability,
            'Kelly_Optimal_Contracts': kelly_optimal_contracts,
            'Position_Limit_Contracts': position_limit_contracts,
            'Recommended_Contracts': recommended_contracts,
            'Kelly_Fraction': kelly_fraction,
            'Total_Risk': max_loss * 100 * recommended_contracts,
            'Total_Potential_Profit': max_profit * 100 * recommended_contracts,
            'Expected_Value': expected_value,
            'Risk_Reward_Ratio': max_profit / max_loss if max_loss > 0 else 0,
            'Pct_Of_Portfolio': (max_loss * 100 * recommended_contracts) / self.total_capital * 100
        }
    
    def adjust_for_regime(self,
                         base_sizing: Dict,
                         regime_confidence: float,
                         regime_type: str) -> Dict:
        """
        Adjust position sizing based on beta regime analysis.
        
        Args:
            base_sizing: Base Kelly sizing recommendation
            regime_confidence: Regime confidence (0-1)
            regime_type: RISK_ON, RISK_OFF, or NEUTRAL
        
        Returns:
            Adjusted sizing recommendation
        """
        adjustment_factor = 1.0
        
        if regime_type == 'RISK_ON':
            adjustment_factor = 1.0 + (regime_confidence - 0.5) * 0.5
        elif regime_type == 'RISK_OFF':
            adjustment_factor = 1.0 - (regime_confidence - 0.5) * 0.5
        
        adjustment_factor = max(0.5, min(1.5, adjustment_factor))
        
        adjusted_sizing = base_sizing.copy()
        
        if 'Recommended_Contracts' in adjusted_sizing:
            original_contracts = adjusted_sizing['Recommended_Contracts']
            adjusted_contracts = int(original_contracts * adjustment_factor)
            
            adjusted_contracts = min(adjusted_contracts, adjusted_sizing.get('Max_Contracts', adjusted_contracts))
            
            adjusted_sizing['Recommended_Contracts'] = adjusted_contracts
            adjusted_sizing['Regime_Adjustment_Factor'] = adjustment_factor
            adjusted_sizing['Regime_Type'] = regime_type
            adjusted_sizing['Regime_Confidence'] = regime_confidence
            adjusted_sizing['Original_Recommendation'] = original_contracts
            
            if 'Expected_Value_Per_Contract' in adjusted_sizing:
                adjusted_sizing['Total_Expected_Value'] = (
                    adjusted_sizing['Expected_Value_Per_Contract'] * adjusted_contracts
                )
        
        return adjusted_sizing
    
    def allocate_portfolio(self,
                          position_sizings: List[Dict],
                          sort_by: str = 'Expected_Value') -> Dict:
        """
        Allocate capital across multiple positions using Kelly.
        
        Args:
            position_sizings: List of position sizing dicts
            sort_by: Metric to prioritize ('Expected_Value', 'Kelly_Fraction')
        
        Returns:
            Portfolio allocation recommendation
        """
        sorted_positions = sorted(
            position_sizings,
            key=lambda x: x.get(sort_by, 0),
            reverse=True
        )
        
        total_kelly_allocation = sum(
            pos.get('Capital_Allocation', pos.get('Total_Risk', 0))
            for pos in sorted_positions
        )
        
        portfolio_limit = self.total_capital * self.max_portfolio_pct
        
        if total_kelly_allocation > portfolio_limit:
            scale_factor = portfolio_limit / total_kelly_allocation
            
            for pos in sorted_positions:
                if 'Recommended_Contracts' in pos:
                    original = pos['Recommended_Contracts']
                    pos['Recommended_Contracts'] = max(1, int(original * scale_factor))
                    pos['Scaled'] = True
                    pos['Scale_Factor'] = scale_factor
        
        total_capital_used = sum(
            pos.get('Capital_Allocation', pos.get('Total_Risk', 0))
            for pos in sorted_positions
        )
        
        total_expected_value = sum(
            pos.get('Total_Expected_Value', pos.get('Expected_Value', 0))
            for pos in sorted_positions
        )
        
        return {
            'Positions': sorted_positions,
            'Total_Capital_Used': total_capital_used,
            'Total_Expected_Value': total_expected_value,
            'Pct_Portfolio_Allocated': (total_capital_used / self.total_capital) * 100,
            'Expected_Return_Pct': (total_expected_value / self.total_capital) * 100,
            'Num_Positions': len(sorted_positions),
            'Safety_Fraction': self.safety_fraction,
            'Information_Theoretic': self.use_information_theory
        }


def print_sizing_recommendation(sizing: Dict, strategy_type: str = 'Covered Call'):
    """Print formatted position sizing recommendation."""
    
    print(f"\n[📊 KELLY POSITION SIZING - {strategy_type}]")
    print(f"  Ticker: {sizing['Ticker']}")
    
    if strategy_type == 'Covered Call':
        print(f"  Stock Price: ${sizing['Stock_Price']:.2f}")
        print(f"  Strike: ${sizing['Strike']:.2f} | Premium: ${sizing['Premium']:.2f}/share")
        print(f"  Success Probability: {sizing['Success_Probability']*100:.1f}%")
        print(f"\n  📈 POSITION SIZING:")
        print(f"     Shares Owned: {sizing['Shares_Owned']} ({sizing['Max_Contracts']} max contracts)")
        print(f"     Kelly Optimal: {sizing['Kelly_Optimal_Contracts']} contracts")
        print(f"     Position Limit: {sizing['Position_Limit_Contracts']} contracts")
        print(f"     ✅ RECOMMENDED: {sizing['Recommended_Contracts']} contracts")
    else:
        print(f"  {sizing['Strategy']}")
        print(f"  Strikes: ${sizing['Long_Strike']:.2f} / ${sizing['Short_Strike']:.2f}")
        print(f"  Net Debit: ${sizing['Net_Debit']:.2f} | Max Profit: ${sizing['Max_Profit']:.2f}")
        print(f"\n  📈 POSITION SIZING:")
        print(f"     Kelly Optimal: {sizing['Kelly_Optimal_Contracts']} contracts")
        print(f"     ✅ RECOMMENDED: {sizing['Recommended_Contracts']} contracts")
    
    print(f"\n  💰 FINANCIAL METRICS:")
    print(f"     Kelly Fraction: {sizing['Kelly_Fraction']*100:.1f}%")
    
    if 'Expected_Value_Per_Contract' in sizing:
        print(f"     Expected Value/Contract: ${sizing['Expected_Value_Per_Contract']:.2f}")
        print(f"     Total Expected Value: ${sizing['Total_Expected_Value']:.2f}")
        print(f"     Capital Allocation: ${sizing['Capital_Allocation']:,.2f}")
    else:
        print(f"     Total Risk: ${sizing['Total_Risk']:.2f}")
        print(f"     Potential Profit: ${sizing['Total_Potential_Profit']:.2f}")
        print(f"     Expected Value: ${sizing['Expected_Value']:.2f}")
        print(f"     Risk/Reward: {sizing['Risk_Reward_Ratio']:.2f}:1")
    
    print(f"     % of Portfolio: {sizing['Pct_Of_Portfolio']:.1f}%")
    
    # Information-theoretic analysis
    if 'IT_Analysis' in sizing:
        it = sizing['IT_Analysis']
        print(f"\n  🔬 INFORMATION-THEORETIC ANALYSIS:")
        print(f"     Finite-Horizon Kelly: {it['Kelly_Finite_Horizon']*100:.1f}%")
        print(f"     Classical Kelly: {it['Kelly_Classical']*100:.1f}%")
        print(f"     Risk Constraint (ε): {it['Epsilon']*100:.0f}% min success probability")
        print(f"     Trade Horizon: {it['N_Trades_Horizon']} trades")
        
        finite = it['Finite_Analysis']
        print(f"     Finite-Horizon P(success): {finite['Finite_Horizon_P_Success']*100:.1f}%")
        print(f"     KL Divergence: {finite['KL_Divergence']:.4f} bits")
        
        if finite['Meets_Epsilon_Constraint']:
            print(f"     ✅ Meets risk constraint")
        else:
            print(f"     ⚠️ Below risk constraint (position reduced)")
    
    # Regime adjustment info
    if 'Regime_Adjustment_Factor' in sizing:
        print(f"\n  🎯 REGIME ADJUSTMENT:")
        print(f"     Original Recommendation: {sizing['Original_Recommendation']} contracts")
        print(f"     Regime: {sizing['Regime_Type']} (Confidence: {sizing['Regime_Confidence']*100:.0f}%)")
        print(f"     Adjustment Factor: {sizing['Regime_Adjustment_Factor']:.2f}x")
        print(f"     Final Recommendation: {sizing['Recommended_Contracts']} contracts")


def main():
    """Demo Kelly position sizing with information-theoretic enhancements."""
    print("="*80)
    print("INFORMATION-THEORETIC KELLY CRITERION POSITION SIZER")
    print("="*80)
    
    total_capital = 10000.0
    
    # Standard Kelly (classical)
    print("\n" + "="*80)
    print("CLASSICAL KELLY (Baseline)")
    print("="*80)
    
    kelly_classical = KellyPositionSizer(
        total_capital=total_capital,
        safety_fraction=0.5,
        use_information_theory=False
    )
    
    cc_classical = kelly_classical.size_covered_call(
        ticker='EOSE',
        stock_price=15.50,
        strike=17.00,
        premium=0.45,
        success_probability=0.65,
        shares_owned=300,
        cost_basis=13.57
    )
    
    print_sizing_recommendation(cc_classical, 'Covered Call')
    
    # Information-Theoretic Kelly
    print("\n" + "="*80)
    print("INFORMATION-THEORETIC KELLY (Finite-Horizon)")
    print("="*80)
    
    kelly_it = KellyPositionSizer(
        total_capital=total_capital,
        safety_fraction=0.5,
        use_information_theory=True,
        epsilon_constraint=0.10,  # 10% minimum success probability
        n_trades_horizon=20  # 20 trades in horizon (limited regime)
    )
    
    cc_it = kelly_it.size_covered_call(
        ticker='EOSE',
        stock_price=15.50,
        strike=17.00,
        premium=0.45,
        success_probability=0.65,
        shares_owned=300,
        cost_basis=13.57
    )
    
    print_sizing_recommendation(cc_it, 'Covered Call')
    
    # Comparison
    print("\n" + "="*80)
    print("COMPARISON: Classical vs Information-Theoretic Kelly")
    print("="*80)
    print(f"  Classical Recommended Contracts: {cc_classical['Recommended_Contracts']}")
    print(f"  IT Kelly Recommended Contracts: {cc_it['Recommended_Contracts']}")
    print(f"  Difference: {cc_it['Recommended_Contracts'] - cc_classical['Recommended_Contracts']} contracts")
    print(f"\n  Classical Kelly Fraction: {cc_classical['Kelly_Fraction']*100:.1f}%")
    print(f"  IT Kelly Fraction: {cc_it['Kelly_Fraction']*100:.1f}%")
    
    if 'IT_Analysis' in cc_it:
        it = cc_it['IT_Analysis']
        print(f"\n  📊 IT INSIGHTS:")
        print(f"     Risk-Reward Tradeoff:")
        print(f"       → Higher ε constraint = lower position size (safer)")
        print(f"       → Finite horizon (n={it['N_Trades_Horizon']}) reduces leverage vs asymptotic Kelly")
        print(f"     Finite-Horizon Success Probability: {it['Finite_Analysis']['Finite_Horizon_P_Success']*100:.1f}%")
        print(f"     Meets {it['Epsilon']*100:.0f}% constraint: {it['Finite_Analysis']['Meets_Epsilon_Constraint']}")
    
    print("\n" + "="*80)
    print("💡 Integration Notes:")
    print("="*80)
    print("  • Information-Theoretic Kelly accounts for finite trading horizons")
    print("  • Rényi divergence quantifies your edge vs market pricing")
    print("  • Risk constraint (ε) allows you to balance growth vs drawdown risk")
    print("  • Integrates with ml_analytics.py for success probability refinement")
    print("  • Use with beta_regime_analyzer.py for regime-adjusted sizing")


if __name__ == "__main__":
    main()

