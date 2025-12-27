"""
Stock Portfolio Analysis - Comparing Tech Giants
Author: Sofia Herrmann
Description: Analyzes and compares 5 tech stocks with key financial metrics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# Set style for professional-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

class StockPortfolioAnalyzer:
    """
    A class to analyze and compare multiple stocks in a portfolio.
    Calculates returns, volatility, and creates visualizations.
    """
    
    def __init__(self, stock_symbols, start_date, end_date):
        """
        Initialize the analyzer with stock symbols and date range.
        
        Parameters:
        - stock_symbols (list): List of stock ticker symbols
        - start_date (str): Start date in 'YYYY-MM-DD' format
        - end_date (str): End date in 'YYYY-MM-DD' format
        """
        self.symbols = stock_symbols
        self.start_date = start_date
        self.end_date = end_date
        self.data = self.generate_sample_data()
        
    def generate_sample_data(self):
        """
        Generate realistic sample stock data for demonstration.
        In production, this would use yfinance or Alpha Vantage API.
        """
        # Generate dates
        date_range = pd.date_range(start=self.start_date, end=self.end_date, freq='D')
        
        # Starting prices for each stock
        starting_prices = {
            'AAPL': 150,
            'MSFT': 300,
            'GOOGL': 140,
            'AMZN': 170,
            'TSLA': 250
        }
        
        data = {}
        np.random.seed(42)  # For reproducibility
        
        for symbol in self.symbols:
            # Generate realistic price movements
            returns = np.random.normal(0.0005, 0.02, len(date_range))  # Daily returns
            price = starting_prices[symbol]
            prices = [price]
            
            for ret in returns[1:]:
                price = price * (1 + ret)
                prices.append(price)
            
            data[symbol] = prices
        
        df = pd.DataFrame(data, index=date_range)
        return df
    
    def calculate_returns(self):
        """Calculate daily and cumulative returns for each stock."""
        daily_returns = self.data.pct_change().dropna()
        cumulative_returns = (1 + daily_returns).cumprod() - 1
        return daily_returns, cumulative_returns
    
    def calculate_metrics(self):
        """Calculate key performance metrics for each stock."""
        daily_returns, cumulative_returns = self.calculate_returns()
        
        metrics = pd.DataFrame({
            'Total Return (%)': cumulative_returns.iloc[-1] * 100,
            'Avg Daily Return (%)': daily_returns.mean() * 100,
            'Volatility (%)': daily_returns.std() * 100,
            'Sharpe Ratio': (daily_returns.mean() / daily_returns.std()) * np.sqrt(252),
            'Max Drawdown (%)': self.calculate_max_drawdown() * 100
        })
        
        return metrics.round(2)
    
    def calculate_max_drawdown(self):
        """Calculate maximum drawdown for each stock."""
        cumulative = (1 + self.data.pct_change().fillna(0)).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def plot_price_comparison(self):
        """Plot normalized price comparison of all stocks."""
        # Normalize prices to start at 100
        normalized = (self.data / self.data.iloc[0]) * 100
        
        plt.figure(figsize=(14, 7))
        for column in normalized.columns:
            plt.plot(normalized.index, normalized[column], label=column, linewidth=2)
        
        plt.title('Stock Price Comparison (Normalized to 100)', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Normalized Price', fontsize=12)
        plt.legend(loc='best', fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('price_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: price_comparison.png")
        plt.close()
    
    def plot_returns_distribution(self):
        """Plot distribution of daily returns for each stock."""
        daily_returns, _ = self.calculate_returns()
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        
        for i, column in enumerate(daily_returns.columns):
            axes[i].hist(daily_returns[column] * 100, bins=50, alpha=0.7, 
                        color=sns.color_palette()[i], edgecolor='black')
            axes[i].set_title(f'{column} Daily Returns', fontweight='bold')
            axes[i].set_xlabel('Return (%)')
            axes[i].set_ylabel('Frequency')
            axes[i].axvline(0, color='red', linestyle='--', linewidth=1)
        
        # Remove extra subplot
        fig.delaxes(axes[-1])
        
        plt.suptitle('Distribution of Daily Returns', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('returns_distribution.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: returns_distribution.png")
        plt.close()
    
    def plot_risk_return(self):
        """Plot risk vs return scatter plot."""
        daily_returns, _ = self.calculate_returns()
        
        avg_returns = daily_returns.mean() * 252 * 100  # Annualized
        volatility = daily_returns.std() * np.sqrt(252) * 100  # Annualized
        
        plt.figure(figsize=(10, 7))
        colors = sns.color_palette('husl', len(self.symbols))
        
        for i, symbol in enumerate(self.symbols):
            plt.scatter(volatility[symbol], avg_returns[symbol], 
                       s=200, c=[colors[i]], alpha=0.7, edgecolors='black', linewidth=2)
            plt.annotate(symbol, (volatility[symbol], avg_returns[symbol]), 
                        fontsize=12, fontweight='bold', ha='center', va='center')
        
        plt.title('Risk vs Return Analysis', fontsize=16, fontweight='bold')
        plt.xlabel('Annualized Volatility (%)', fontsize=12)
        plt.ylabel('Annualized Return (%)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('risk_return_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: risk_return_analysis.png")
        plt.close()
    
    def plot_correlation_heatmap(self):
        """Plot correlation heatmap of stock returns."""
        daily_returns, _ = self.calculate_returns()
        correlation = daily_returns.corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   fmt='.2f', annot_kws={'size': 12})
        plt.title('Correlation Matrix of Stock Returns', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: correlation_heatmap.png")
        plt.close()
    
    def generate_report(self):
        """Generate a comprehensive analysis report."""
        print("\n" + "="*60)
        print("STOCK PORTFOLIO ANALYSIS REPORT")
        print("="*60)
        print(f"\nAnalysis Period: {self.start_date} to {self.end_date}")
        print(f"Stocks Analyzed: {', '.join(self.symbols)}")
        
        print("\n" + "-"*60)
        print("KEY PERFORMANCE METRICS")
        print("-"*60)
        metrics = self.calculate_metrics()
        print(metrics.to_string())
        
        print("\n" + "-"*60)
        print("INSIGHTS")
        print("-"*60)
        
        # Best performer
        best_stock = metrics['Total Return (%)'].idxmax()
        best_return = metrics.loc[best_stock, 'Total Return (%)']
        print(f"• Best Performer: {best_stock} with {best_return:.2f}% total return")
        
        # Lowest volatility
        safest_stock = metrics['Volatility (%)'].idxmin()
        safest_vol = metrics.loc[safest_stock, 'Volatility (%)']
        print(f"• Lowest Volatility: {safest_stock} with {safest_vol:.2f}% volatility")
        
        # Best Sharpe ratio
        best_sharpe = metrics['Sharpe Ratio'].idxmax()
        sharpe_value = metrics.loc[best_sharpe, 'Sharpe Ratio']
        print(f"• Best Risk-Adjusted Return: {best_sharpe} with Sharpe Ratio of {sharpe_value:.2f}")
        
        print("\n" + "="*60)
        print("Generating visualizations...")
        print("="*60 + "\n")


def main():
    """Main function to run the portfolio analysis."""
    
    # Define portfolio
    stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    
    # Define time period (1 year of data)
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
    
    # Create analyzer
    analyzer = StockPortfolioAnalyzer(stocks, start_date, end_date)
    
    # Generate report
    analyzer.generate_report()
    
    # Create visualizations
    analyzer.plot_price_comparison()
    analyzer.plot_returns_distribution()
    analyzer.plot_risk_return()
    analyzer.plot_correlation_heatmap()
    
    print("\n✅ Analysis complete! All charts saved to current directory.")
    print("\nFiles created:")
    print("  • price_comparison.png")
    print("  • returns_distribution.png")
    print("  • risk_return_analysis.png")
    print("  • correlation_heatmap.png")


if __name__ == "__main__":
    main()
