#!/usr/bin/env python3
"""
Visualization Dashboard for Security Analytics
Creates comprehensive visualizations of training data and predictions
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 10)

class SecurityVisualizationDashboard:
    """Create visualizations for security analytics"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.load_data()
    
    def load_data(self):
        """Load data from JSONL file"""
        print(f"📂 Loading data from {self.data_path}...")
        data = []
        with open(self.data_path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        
        # Parse data
        features_list = []
        for item in data:
            row = item['features'].copy()
            row['timestamp'] = item['timestamp']
            row['hasAnomaly'] = item['labels']['hasAnomaly']
            row['anomalyTypes'] = ','.join(item['labels']['anomalyTypes'])
            row['severity'] = item['labels']['maxSeverity']
            features_list.append(row)
        
        self.df = pd.DataFrame(features_list)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        
        print(f"✓ Loaded {len(self.df)} records")
        print(f"   Anomalies: {self.df['hasAnomaly'].sum()}")
        print(f"   Normal: {(~self.df['hasAnomaly']).sum()}")
    
    def create_dashboard(self, output_file='dashboard.png'):
        """Create comprehensive dashboard"""
        print("\n📊 Creating visualization dashboard...")
        
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        # 1. Price and Volume Over Time
        ax1 = fig.add_subplot(gs[0, :])
        self.plot_price_volume_timeline(ax1)
        
        # 2. Anomaly Distribution
        ax2 = fig.add_subplot(gs[1, 0])
        self.plot_anomaly_distribution(ax2)
        
        # 3. Anomaly Types
        ax3 = fig.add_subplot(gs[1, 1])
        self.plot_anomaly_types(ax3)
        
        # 4. Volume Distribution
        ax4 = fig.add_subplot(gs[1, 2])
        self.plot_volume_distribution(ax4)
        
        # 5. Volatility Analysis
        ax5 = fig.add_subplot(gs[2, 0])
        self.plot_volatility_analysis(ax5)
        
        # 6. Price Range Analysis
        ax6 = fig.add_subplot(gs[2, 1])
        self.plot_price_range_analysis(ax6)
        
        # 7. Volume Changes
        ax7 = fig.add_subplot(gs[2, 2])
        self.plot_volume_changes(ax7)
        
        # 8. Feature Correlation Heatmap
        ax8 = fig.add_subplot(gs[3, :])
        self.plot_correlation_heatmap(ax8)
        
        plt.suptitle('🛡️ Blockchain Security Analytics Dashboard', 
                     fontsize=20, fontweight='bold', y=0.995)
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Dashboard saved to {output_file}")
        plt.close()
    
    def plot_price_volume_timeline(self, ax):
        """Plot price and volume over time with anomalies highlighted"""
        ax2 = ax.twinx()
        
        # Plot closing price
        ax.plot(self.df['timestamp'], self.df['close'], 
                label='Close Price', color='blue', linewidth=2)
        
        # Plot volume
        ax2.plot(self.df['timestamp'], self.df['volumeUsd'], 
                 label='Volume USD', color='green', alpha=0.6, linewidth=1.5)
        
        # Highlight anomalies
        anomalies = self.df[self.df['hasAnomaly']]
        if len(anomalies) > 0:
            ax.scatter(anomalies['timestamp'], anomalies['close'], 
                      color='red', s=100, marker='x', linewidths=3, 
                      label='Anomalies', zorder=5)
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Close Price', color='blue')
        ax2.set_ylabel('Volume (USD)', color='green')
        ax.tick_params(axis='y', labelcolor='blue')
        ax2.tick_params(axis='y', labelcolor='green')
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        ax.set_title('Price & Volume Timeline with Anomalies', fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    def plot_anomaly_distribution(self, ax):
        """Plot anomaly vs normal distribution"""
        counts = self.df['hasAnomaly'].value_counts()
        colors = ['#2ecc71', '#e74c3c']
        labels = ['Normal', 'Anomaly']
        
        wedges, texts, autotexts = ax.pie(counts, labels=labels, autopct='%1.1f%%',
                                            colors=colors, startangle=90,
                                            textprops={'fontsize': 12, 'weight': 'bold'})
        
        ax.set_title('Anomaly Distribution', fontweight='bold', pad=20)
    
    def plot_anomaly_types(self, ax):
        """Plot distribution of anomaly types"""
        anomaly_types = []
        for types_str in self.df[self.df['hasAnomaly']]['anomalyTypes']:
            if types_str:
                anomaly_types.extend(types_str.split(','))
        
        if anomaly_types:
            type_counts = pd.Series(anomaly_types).value_counts()
            colors = sns.color_palette('Set2', len(type_counts))
            type_counts.plot(kind='barh', ax=ax, color=colors)
            ax.set_xlabel('Count')
            ax.set_title('Anomaly Types Distribution', fontweight='bold')
        else:
            ax.text(0.5, 0.5, 'No anomaly types recorded', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Anomaly Types Distribution', fontweight='bold')
    
    def plot_volume_distribution(self, ax):
        """Plot volume distribution"""
        normal = self.df[~self.df['hasAnomaly']]['volumeUsd']
        anomaly = self.df[self.df['hasAnomaly']]['volumeUsd']
        
        ax.hist(normal, bins=20, alpha=0.6, label='Normal', color='green')
        ax.hist(anomaly, bins=20, alpha=0.6, label='Anomaly', color='red')
        
        ax.set_xlabel('Volume (USD)')
        ax.set_ylabel('Frequency')
        ax.set_title('Volume Distribution', fontweight='bold')
        ax.legend()
        ax.set_yscale('log')
    
    def plot_volatility_analysis(self, ax):
        """Plot volatility comparison"""
        data_to_plot = [
            self.df[~self.df['hasAnomaly']]['volatility'],
            self.df[self.df['hasAnomaly']]['volatility']
        ]
        
        bp = ax.boxplot(data_to_plot, labels=['Normal', 'Anomaly'],
                        patch_artist=True, showmeans=True)
        
        colors = ['lightgreen', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        ax.set_ylabel('Volatility')
        ax.set_title('Volatility Comparison', fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    def plot_price_range_analysis(self, ax):
        """Plot price range analysis"""
        data_to_plot = [
            self.df[~self.df['hasAnomaly']]['priceRange'],
            self.df[self.df['hasAnomaly']]['priceRange']
        ]
        
        bp = ax.boxplot(data_to_plot, labels=['Normal', 'Anomaly'],
                        patch_artist=True, showmeans=True)
        
        colors = ['lightgreen', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        ax.set_ylabel('Price Range')
        ax.set_title('Price Range Comparison', fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    def plot_volume_changes(self, ax):
        """Plot volume changes over time"""
        ax.plot(self.df['timestamp'], self.df['volumeChange1'], 
               label='Volume Change', color='purple', linewidth=1.5)
        
        # Add zero line
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
        
        # Highlight anomalies
        anomalies = self.df[self.df['hasAnomaly']]
        if len(anomalies) > 0:
            ax.scatter(anomalies['timestamp'], anomalies['volumeChange1'],
                      color='red', s=50, marker='x', linewidths=2, 
                      label='Anomalies', zorder=5)
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Volume Change Ratio')
        ax.set_title('Volume Changes Over Time', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    def plot_correlation_heatmap(self, ax):
        """Plot feature correlation heatmap"""
        # Select numeric features
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'volumeUsd',
                       'priceRange', 'bodySize', 'volatility', 'zScore',
                       'distanceFromMean', 'priceChange1', 'volumeChange1']
        
        corr = self.df[numeric_cols].corr()
        
        sns.heatmap(corr, annot=False, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
        
        ax.set_title('Feature Correlation Heatmap', fontweight='bold', pad=10)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        plt.setp(ax.yaxis.get_majorticklabels(), rotation=0)
    
    def create_anomaly_timeline(self, output_file='anomaly_timeline.png'):
        """Create detailed anomaly timeline"""
        print("\n📈 Creating anomaly timeline...")
        
        fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
        
        # Price with anomalies
        axes[0].plot(self.df['timestamp'], self.df['close'], 
                    label='Close Price', color='blue', linewidth=2)
        anomalies = self.df[self.df['hasAnomaly']]
        if len(anomalies) > 0:
            axes[0].scatter(anomalies['timestamp'], anomalies['close'],
                          color='red', s=150, marker='X', linewidths=2,
                          label='Anomalies', zorder=5, edgecolors='black')
        axes[0].set_ylabel('Price')
        axes[0].set_title('Price Timeline', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Volume with anomalies
        axes[1].fill_between(self.df['timestamp'], self.df['volumeUsd'],
                            color='green', alpha=0.5, label='Volume USD')
        if len(anomalies) > 0:
            axes[1].scatter(anomalies['timestamp'], anomalies['volumeUsd'],
                          color='red', s=150, marker='X', linewidths=2,
                          label='Anomalies', zorder=5, edgecolors='black')
        axes[1].set_ylabel('Volume (USD)')
        axes[1].set_title('Volume Timeline', fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Volatility with anomalies
        axes[2].plot(self.df['timestamp'], self.df['volatility'],
                    color='orange', linewidth=2, label='Volatility')
        if len(anomalies) > 0:
            axes[2].scatter(anomalies['timestamp'], anomalies['volatility'],
                          color='red', s=150, marker='X', linewidths=2,
                          label='Anomalies', zorder=5, edgecolors='black')
        axes[2].set_xlabel('Time')
        axes[2].set_ylabel('Volatility')
        axes[2].set_title('Volatility Timeline', fontweight='bold')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle('🔍 Detailed Anomaly Timeline Analysis', 
                    fontsize=18, fontweight='bold', y=0.995)
        
        for ax in axes:
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Timeline saved to {output_file}")
        plt.close()
    
    def create_statistics_report(self, output_file='statistics_report.txt'):
        """Generate detailed statistics report"""
        print("\n📝 Generating statistics report...")
        
        report = []
        report.append("="*70)
        report.append("BLOCKCHAIN SECURITY ANALYTICS - STATISTICS REPORT")
        report.append("="*70)
        report.append(f"\nReport Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\nData File: {self.data_path}")
        report.append(f"Total Records: {len(self.df)}")
        report.append(f"Time Range: {self.df['timestamp'].min()} to {self.df['timestamp'].max()}")
        
        report.append("\n" + "-"*70)
        report.append("ANOMALY SUMMARY")
        report.append("-"*70)
        report.append(f"Total Anomalies: {self.df['hasAnomaly'].sum()}")
        report.append(f"Anomaly Rate: {self.df['hasAnomaly'].mean()*100:.2f}%")
        report.append(f"Normal Records: {(~self.df['hasAnomaly']).sum()}")
        
        # Anomaly types
        anomaly_types = []
        for types_str in self.df[self.df['hasAnomaly']]['anomalyTypes']:
            if types_str:
                anomaly_types.extend(types_str.split(','))
        
        if anomaly_types:
            report.append("\nAnomaly Types:")
            type_counts = pd.Series(anomaly_types).value_counts()
            for atype, count in type_counts.items():
                report.append(f"  - {atype}: {count}")
        
        report.append("\n" + "-"*70)
        report.append("PRICE STATISTICS")
        report.append("-"*70)
        report.append(f"Mean Close Price: {self.df['close'].mean():.6f}")
        report.append(f"Std Close Price: {self.df['close'].std():.6f}")
        report.append(f"Min Close Price: {self.df['close'].min():.6f}")
        report.append(f"Max Close Price: {self.df['close'].max():.6f}")
        
        report.append("\n" + "-"*70)
        report.append("VOLUME STATISTICS")
        report.append("-"*70)
        report.append(f"Mean Volume (USD): ${self.df['volumeUsd'].mean():,.2f}")
        report.append(f"Std Volume (USD): ${self.df['volumeUsd'].std():,.2f}")
        report.append(f"Min Volume (USD): ${self.df['volumeUsd'].min():,.2f}")
        report.append(f"Max Volume (USD): ${self.df['volumeUsd'].max():,.2f}")
        report.append(f"Total Volume (USD): ${self.df['volumeUsd'].sum():,.2f}")
        
        report.append("\n" + "-"*70)
        report.append("VOLATILITY STATISTICS")
        report.append("-"*70)
        report.append(f"Mean Volatility: {self.df['volatility'].mean():.6f}")
        report.append(f"Max Volatility: {self.df['volatility'].max():.6f}")
        report.append(f"Volatility Std: {self.df['volatility'].std():.6f}")
        
        # Comparison: Normal vs Anomaly
        report.append("\n" + "-"*70)
        report.append("COMPARATIVE ANALYSIS (Normal vs Anomaly)")
        report.append("-"*70)
        
        normal_df = self.df[~self.df['hasAnomaly']]
        anomaly_df = self.df[self.df['hasAnomaly']]
        
        if len(anomaly_df) > 0:
            report.append(f"\nVolume (USD):")
            report.append(f"  Normal Mean: ${normal_df['volumeUsd'].mean():,.2f}")
            report.append(f"  Anomaly Mean: ${anomaly_df['volumeUsd'].mean():,.2f}")
            
            report.append(f"\nVolatility:")
            report.append(f"  Normal Mean: {normal_df['volatility'].mean():.6f}")
            report.append(f"  Anomaly Mean: {anomaly_df['volatility'].mean():.6f}")
            
            report.append(f"\nPrice Range:")
            report.append(f"  Normal Mean: {normal_df['priceRange'].mean():.6f}")
            report.append(f"  Anomaly Mean: {anomaly_df['priceRange'].mean():.6f}")
        
        report.append("\n" + "="*70)
        report.append("END OF REPORT")
        report.append("="*70)
        
        # Save report
        with open(output_file, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"✓ Statistics report saved to {output_file}")
        
        # Also print to console
        print('\n'.join(report))

def main():
    """Main visualization pipeline"""
    print("="*70)
    print("📊 BLOCKCHAIN SECURITY ANALYTICS - VISUALIZATION DASHBOARD")
    print("="*70)
    
    # Find most recent data file
    data_dir = Path('security_data')
    if not data_dir.exists():
        print("\n❌ Error: security_data directory not found!")
        return
    
    jsonl_files = list(data_dir.glob('*.jsonl'))
    if not jsonl_files:
        print("\n❌ Error: No .jsonl files found!")
        return
    
    data_file = max(jsonl_files, key=lambda p: p.stat().st_mtime)
    print(f"\n📁 Using data file: {data_file}")
    
    try:
        # Create dashboard
        dashboard = SecurityVisualizationDashboard(data_file)
        
        # Generate all visualizations
        dashboard.create_dashboard('security_dashboard.png')
        dashboard.create_anomaly_timeline('anomaly_timeline.png')
        dashboard.create_statistics_report('statistics_report.txt')
        
        print("\n" + "="*70)
        print("✅ VISUALIZATION COMPLETE!")
        print("="*70)
        print("\n📦 Generated Files:")
        print("   - security_dashboard.png")
        print("   - anomaly_timeline.png")
        print("   - statistics_report.txt")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

