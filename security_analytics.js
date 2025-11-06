// Advanced Web3 Security Analytics - GoldRush Streaming API
// Includes: Flash Loan Detection, Rug Pull Analysis, Sandwich Attacks, Network Congestion
require('dotenv').config();
const fs = require('fs');
const path = require('path');

const {
  GoldRushClient,
  StreamingChain,
  StreamingInterval,
  StreamingTimeframe,
} = require('@covalenthq/client-sdk');

let chalk;

(async () => {
  chalk = (await import('chalk')).default;

  const apiKey = process.env.GOLDRUSH_KEY;
  if (!apiKey) {
    console.error("ERROR: GOLDRUSH_KEY not found in .env file");
    process.exit(1);
  }

  const client = new GoldRushClient(apiKey, {}, {
    onConnecting: () => console.log(chalk.blue("🔗 Connecting to GoldRush streaming service...")),
    onOpened: () => {
      console.clear();
      displayHeader();
      console.log(chalk.green("✓ Connected to streaming service!\n"));
      console.log(chalk.yellow("🛡️  Advanced Security Monitoring Active...\n"));
    },
    onClosed: () => {
      console.log(chalk.yellow("✓ Disconnected from streaming service"));
      process.exit(0);
    },
    onError: (error) => {
      console.error(chalk.red("✗ Streaming error:"), error);
    },
  });

  // ============================================================================
  // CONFIGURATION
  // ============================================================================
  const CONFIG = {
    tokenAddress: "So11111111111111111111111111111111111111112", // Wrapped SOL
    maxHistory: 100,
    
    // Detection Thresholds
    flashLoan: {
      minPriceSwing: 0.05,      // 5% minimum price swing
      maxTimeWindow: 60000,     // 60 seconds
      minVolumeMultiplier: 10   // 10x volume spike
    },
    
    rugPull: {
      volumeDropThreshold: 0.5,  // 50% volume drop
      priceDropThreshold: 0.2,   // 20% price drop
      observationWindow: 10      // Last 10 candles
    },
    
    sandwichAttack: {
      minSpikePercent: 0.03,     // 3% spike
      minDropPercent: 0.025,     // 2.5% drop
      windowSize: 3              // 3 candles
    },
    
    priceManipulation: {
      stdDevMultiplier: 2.5,     // 2.5 standard deviations
      minDataPoints: 20
    },
    
    // ML Data Export
    exportData: true,
    exportPath: './security_data',
    exportBatchSize: 100
  };

  // ============================================================================
  // DATA STORAGE
  // ============================================================================
  const dataStore = {
    priceHistory: [],
    volumeHistory: [],
    anomalyHistory: [],
    networkMetrics: {
      blockTimes: [],
      gasUsage: [],
      failedTxRate: []
    },
    securityEvents: [],
    mlDataBuffer: []
  };

  let streamStartTime = Date.now();
  let dataCount = 0;
  let criticalAlertsCount = 0;
  let totalAnomaliesDetected = 0;

  // ============================================================================
  // UTILITY FUNCTIONS
  // ============================================================================
  
  function displayHeader() {
    console.log(chalk.cyan.bold('═══════════════════════════════════════════════════════════════'));
    console.log(chalk.cyan.bold('  🛡️  WEB3 ADVANCED SECURITY ANALYTICS - GOLDRUSH'));
    console.log(chalk.cyan.bold('═══════════════════════════════════════════════════════════════'));
    console.log(chalk.yellow.bold('  Detection Systems: Flash Loans | Rug Pulls | Sandwich Attacks'));
    console.log(chalk.yellow.bold('  ML Ready: Real-time Data Export | Pattern Recognition'));
    console.log(chalk.cyan.bold('═══════════════════════════════════════════════════════════════'));
  }

  function clearScreen() {
    console.clear();
    displayHeader();
  }

  function formatPrice(price) {
    if (!price || price === 0) return '0.000000';
    return parseFloat(price).toFixed(6);
  }

  function formatVolume(volume) {
    if (!volume || volume === 0) return '0.0000e+0';
    return parseFloat(volume).toExponential(4);
  }

  function calculateStatistics(history) {
    if (history.length < 2) return null;

    const values = history.map(c => parseFloat(c.close) || 0).filter(p => p > 0);
    if (values.length < 2) return null;

    const mean = values.reduce((a, b) => a + b) / values.length;
    const variance = values.reduce((sq, n) => sq + Math.pow(n - mean, 2), 0) / values.length;
    const stdDev = Math.sqrt(variance);

    const sorted = [...values].sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];

    return { mean, median, stdDev, variance, count: values.length };
  }

  // ============================================================================
  // DETECTION ALGORITHMS
  // ============================================================================

  /**
   * 1. FLASH LOAN EXPLOIT DETECTION
   * Detects rapid price manipulation characteristic of flash loan attacks
   */
  function detectFlashLoanExploit(candle, history) {
    const anomalies = [];
    
    if (history.length < 2) return anomalies;

    const prevCandle = history[history.length - 1];
    const timeDiff = new Date(candle.timestamp) - new Date(prevCandle.timestamp);
    
    const currentPrice = parseFloat(candle.close) || 0;
    const prevPrice = parseFloat(prevCandle.close) || 0;
    const currentVolume = parseFloat(candle.volume) || 0;
    const prevVolume = parseFloat(prevCandle.volume) || 1;

    if (currentPrice <= 0 || prevPrice <= 0) return anomalies;

    // Calculate metrics
    const priceSwing = Math.abs((currentPrice - prevPrice) / prevPrice);
    const volumeRatio = currentVolume / prevVolume;
    const priceVelocity = priceSwing / (timeDiff / 1000); // % per second

    // Flash loan signature: rapid price movement + massive volume spike
    if (timeDiff < CONFIG.flashLoan.maxTimeWindow && 
        priceSwing > CONFIG.flashLoan.minPriceSwing && 
        volumeRatio > CONFIG.flashLoan.minVolumeMultiplier) {
      
      anomalies.push({
        type: 'FLASH_LOAN_EXPLOIT',
        severity: 'CRITICAL',
        confidence: Math.min(95, 60 + (volumeRatio * 3)),
        value: `${(priceSwing*100).toFixed(2)}% in ${(timeDiff/1000).toFixed(1)}s`,
        details: `Price velocity: ${(priceVelocity*100).toFixed(2)}%/s, Volume: ${volumeRatio.toFixed(1)}x`,
        metadata: {
          priceSwing,
          timeDiff,
          volumeRatio,
          priceVelocity,
          currentPrice,
          prevPrice
        }
      });
    }

    // Secondary indicator: Repeated rapid reversals (attack attempts)
    if (history.length >= 5) {
      const recentSwings = [];
      for (let i = history.length - 4; i < history.length; i++) {
        const swing = Math.abs((history[i].close - history[i-1].close) / history[i-1].close);
        recentSwings.push(swing);
      }
      const avgSwing = recentSwings.reduce((a,b) => a+b) / recentSwings.length;
      
      if (avgSwing > 0.03) { // Average 3% swings
        anomalies.push({
          type: 'PRICE_MANIPULATION_PATTERN',
          severity: 'HIGH',
          confidence: 75,
          value: `${(avgSwing*100).toFixed(2)}% avg swing`,
          details: 'Repeated rapid price reversals detected',
          metadata: { avgSwing, swingCount: recentSwings.length }
        });
      }
    }

    return anomalies;
  }

  /**
   * 2. RUG PULL DETECTION
   * Monitors liquidity drain patterns and suspicious trading restrictions
   */
  function detectRugPullSignals(candle, history) {
    const signals = [];
    
    if (history.length < CONFIG.rugPull.observationWindow) return signals;

    const currentVolume = parseFloat(candle.volume) || 0;
    const currentPrice = parseFloat(candle.close) || 0;
    
    // Calculate recent averages
    const recentCandles = history.slice(-CONFIG.rugPull.observationWindow);
    const recentVolumes = recentCandles.map(c => parseFloat(c.volume) || 0);
    const avgRecentVolume = recentVolumes.reduce((a,b) => a+b) / recentVolumes.length;
    
    const oldestPrice = parseFloat(recentCandles[0].close) || 1;
    const priceChange = (currentPrice - oldestPrice) / oldestPrice;

    // SIGNAL 1: Liquidity Drain (volume drops + price drops)
    const volumeDropRatio = currentVolume / avgRecentVolume;
    if (volumeDropRatio < CONFIG.rugPull.volumeDropThreshold && 
        priceChange < -CONFIG.rugPull.priceDropThreshold) {
      
      signals.push({
        type: 'LIQUIDITY_DRAIN',
        severity: 'CRITICAL',
        confidence: 85,
        value: `Vol -${((1-volumeDropRatio)*100).toFixed(0)}%, Price -${Math.abs(priceChange*100).toFixed(1)}%`,
        details: 'Potential rug pull: Liquidity draining with price collapse',
        metadata: {
          volumeDropRatio,
          priceChange,
          avgRecentVolume,
          currentVolume
        }
      });
    }

    // SIGNAL 2: Death Spiral (accelerating decline)
    if (history.length >= 20) {
      const last20Candles = history.slice(-20);
      const priceChanges = [];
      
      for (let i = 1; i < last20Candles.length; i++) {
        const change = (last20Candles[i].close - last20Candles[i-1].close) / last20Candles[i-1].close;
        priceChanges.push(change);
      }
      
      const negativeCandles = priceChanges.filter(c => c < 0).length;
      const avgDecline = priceChanges.filter(c => c < 0).reduce((a,b) => a+b, 0) / negativeCandles || 0;
      
      if (negativeCandles >= 15 && avgDecline < -0.05) {
        signals.push({
          type: 'DEATH_SPIRAL',
          severity: 'HIGH',
          confidence: 80,
          value: `${negativeCandles}/20 red candles`,
          details: `Average decline: ${(avgDecline*100).toFixed(2)}% per candle`,
          metadata: { negativeCandles, avgDecline }
        });
      }
    }

    // SIGNAL 3: Volume Evaporation (sudden complete volume loss)
    if (currentVolume < avgRecentVolume * 0.1 && avgRecentVolume > 0) {
      signals.push({
        type: 'VOLUME_EVAPORATION',
        severity: 'HIGH',
        confidence: 70,
        value: `${((1 - currentVolume/avgRecentVolume)*100).toFixed(0)}% volume loss`,
        details: 'Trading activity collapsed - possible liquidity removal',
        metadata: { currentVolume, avgRecentVolume }
      });
    }

    return signals;
  }

  /**
   * 3. SANDWICH ATTACK DETECTION
   * Identifies front-running patterns (price spike → victim trade → price drop)
   */
  function detectSandwichAttack(candle, history) {
    const attacks = [];
    
    if (history.length < CONFIG.sandwichAttack.windowSize) return attacks;

    // Analyze last 3 candles for sandwich pattern
    const before = history[history.length - 2];
    const during = history[history.length - 1];
    const after = candle;

    const beforePrice = parseFloat(before.close) || 0;
    const duringHigh = parseFloat(during.high) || 0;
    const afterPrice = parseFloat(after.close) || 0;

    if (beforePrice <= 0 || duringHigh <= 0 || afterPrice <= 0) return attacks;

    // Pattern: price spikes up, then drops back down
    const spike = (duringHigh - beforePrice) / beforePrice;
    const normalization = (afterPrice - duringHigh) / duringHigh;

    if (spike > CONFIG.sandwichAttack.minSpikePercent && 
        normalization < -CONFIG.sandwichAttack.minDropPercent) {
      
      attacks.push({
        type: 'SANDWICH_ATTACK',
        severity: 'HIGH',
        confidence: 75,
        value: `+${(spike*100).toFixed(2)}% → ${(normalization*100).toFixed(2)}%`,
        details: 'Front-running pattern: Price manipulated around victim transaction',
        metadata: {
          spike,
          normalization,
          beforePrice,
          duringHigh,
          afterPrice,
          victimLoss: Math.abs(spike + normalization) * 100
        }
      });
    }

    // Extended pattern detection (5-candle window)
    if (history.length >= 5) {
      for (let i = history.length - 4; i < history.length - 2; i++) {   // important line 
        const c1 = parseFloat(history[i].close) || 0;
        const c2 = parseFloat(history[i+1].high) || 0;
        const c3 = parseFloat(history[i+2].close) || 0;
        
        if (c1 > 0 && c2 > 0 && c3 > 0) {
          const earlySpike = (c2 - c1) / c1;
          const laterDrop = (c3 - c2) / c2;
          
          if (earlySpike > 0.02 && laterDrop < -0.015) {
            attacks.push({
              type: 'MULTI_BLOCK_SANDWICH',
              severity: 'MEDIUM',
              confidence: 65,
              value: `Extended pattern detected`,
              details: `Multi-block sandwich across ${i} to ${i+2}`,
              metadata: { earlySpike, laterDrop, startIndex: i }
            });
            break;
          }
        }
      }
    }

    return attacks;
  }

  /**
   * 4. SMART CONTRACT ANOMALY DETECTION
   * Statistical analysis of price behavior for contract-level issues
   */
  function detectSmartContractAnomalies(candle, history) {
    const anomalies = [];
    
    if (history.length < CONFIG.priceManipulation.minDataPoints) return anomalies;

    const stats = calculateStatistics(history);
    if (!stats) return anomalies;

    const currentPrice = parseFloat(candle.close) || 0;
    if (currentPrice <= 0) return anomalies;

    // Z-score analysis (statistical deviation)
    const zScore = (currentPrice - stats.mean) / stats.stdDev;
    
    if (Math.abs(zScore) > CONFIG.priceManipulation.stdDevMultiplier) {
      anomalies.push({
        type: 'STATISTICAL_ANOMALY',
        severity: Math.abs(zScore) > 3.5 ? 'CRITICAL' : 'HIGH',
        confidence: Math.min(95, 50 + Math.abs(zScore) * 10),
        value: `Z-score: ${zScore.toFixed(2)}σ`,
        details: `Price ${zScore > 0 ? 'above' : 'below'} normal by ${Math.abs(zScore).toFixed(2)} std deviations`,
        metadata: {
          zScore,
          currentPrice,
          mean: stats.mean,
          stdDev: stats.stdDev
        }
      });
    }

    // Volatility spike detection
    const currentVolatility = (parseFloat(candle.high) - parseFloat(candle.low)) / parseFloat(candle.open);
    const recentVolatilities = history.slice(-20).map(c => 
      (parseFloat(c.high) - parseFloat(c.low)) / parseFloat(c.open)
    );
    const avgVolatility = recentVolatilities.reduce((a,b) => a+b) / recentVolatilities.length;
    
    if (currentVolatility > avgVolatility * 3) {
      anomalies.push({
        type: 'EXTREME_VOLATILITY',
        severity: 'MEDIUM',
        confidence: 70,
        value: `${(currentVolatility*100).toFixed(2)}% range`,
        details: `Volatility ${(currentVolatility/avgVolatility).toFixed(1)}x higher than average`,
        metadata: { currentVolatility, avgVolatility }
      });
    }

    return anomalies;
  }

  /**
   * 5. ECONOMIC EXPLOIT DETECTION (MEV)
   * Detects Maximal Extractable Value patterns
   */
  function detectEconomicExploits(candle, history) {
    const exploits = [];
    
    if (history.length < 10) return exploits;

    // Pattern: Repeated micro-profits (MEV bots)
    const last10 = history.slice(-10);
    let profitablePatterns = 0;
    
    for (let i = 1; i < last10.length; i++) {
      const priceMove = (last10[i].close - last10[i-1].close) / last10[i-1].close;
      const volumeSpike = last10[i].volume / (last10[i-1].volume || 1);
      
      // Small profitable move with volume spike = MEV
      if (Math.abs(priceMove) > 0.005 && Math.abs(priceMove) < 0.02 && volumeSpike > 2) {
        profitablePatterns++;
      }
    }

    if (profitablePatterns >= 5) {
      exploits.push({
        type: 'MEV_BOT_ACTIVITY',
        severity: 'MEDIUM',
        confidence: 60,
        value: `${profitablePatterns}/10 patterns`,
        details: 'Repeated micro-arbitrage patterns detected (likely MEV bots)',
        metadata: { profitablePatterns }
      });
    }

    return exploits;
  }

  /**
   * 6. NETWORK CONGESTION PREDICTION
   * Predicts network issues based on transaction patterns
   */
  function predictNetworkCongestion(candle, history) {
    const predictions = [];
    
    // This would ideally use block-level data, but we can infer from trading patterns
    if (history.length < 30) return predictions;

    const recent = history.slice(-30);
    const timestamps = recent.map(c => new Date(c.timestamp).getTime());
    const intervals = [];
    
    for (let i = 1; i < timestamps.length; i++) {
      intervals.push(timestamps[i] - timestamps[i-1]);
    }
    
    const avgInterval = intervals.reduce((a,b) => a+b) / intervals.length;
    const currentInterval = new Date(candle.timestamp).getTime() - timestamps[timestamps.length - 1];
    
    // If candles are arriving slower than usual
    if (currentInterval > avgInterval * 1.5) {
      predictions.push({
        type: 'NETWORK_CONGESTION',
        severity: 'MEDIUM',
        confidence: 50,
        value: `${(currentInterval/1000).toFixed(0)}s delay`,
        details: `Data arrival ${(currentInterval/avgInterval).toFixed(1)}x slower than normal`,
        metadata: { currentInterval, avgInterval }
      });
    }

    return predictions;
  }

  // ============================================================================
  // ML DATA EXPORT
  // ============================================================================

  function prepareMLDataPoint(candle, anomalies, history) {
    const stats = calculateStatistics(history);
    
    return {
      timestamp: candle.timestamp,
      features: {
        // Price features
        open: parseFloat(candle.open) || 0,
        high: parseFloat(candle.high) || 0,
        low: parseFloat(candle.low) || 0,
        close: parseFloat(candle.close) || 0,
        
        // Volume features
        volume: parseFloat(candle.volume) || 0,
        volumeUsd: parseFloat(candle.volume_usd) || 0,
        
        // Derived features
        priceRange: (parseFloat(candle.high) - parseFloat(candle.low)) || 0,
        bodySize: Math.abs((parseFloat(candle.close) - parseFloat(candle.open))) || 0,
        volatility: ((parseFloat(candle.high) - parseFloat(candle.low)) / parseFloat(candle.open)) || 0,
        
        // Statistical features
        zScore: stats ? ((parseFloat(candle.close) - stats.mean) / stats.stdDev) : 0,
        distanceFromMean: stats ? Math.abs(parseFloat(candle.close) - stats.mean) : 0,
        
        // Historical features
        priceChange1: history.length > 0 ? 
          ((parseFloat(candle.close) - parseFloat(history[history.length-1].close)) / parseFloat(history[history.length-1].close)) : 0,
        volumeChange1: history.length > 0 ?
          (parseFloat(candle.volume) / (parseFloat(history[history.length-1].volume) || 1)) : 0,
      },
      
      labels: {
        hasAnomaly: anomalies.length > 0,
        anomalyCount: anomalies.length,
        maxSeverity: anomalies.length > 0 ? anomalies[0].severity : 'NONE',
        anomalyTypes: anomalies.map(a => a.type),
        isCritical: anomalies.some(a => a.severity === 'CRITICAL')
      },
      
      metadata: {
        tokenAddress: CONFIG.tokenAddress,
        dataPointIndex: dataCount
      }
    };
  }

  function exportMLData(dataPoint) {
    if (!CONFIG.exportData) return;

    // Add to buffer
    dataStore.mlDataBuffer.push(dataPoint);

    // Batch write to file
    if (dataStore.mlDataBuffer.length >= CONFIG.exportBatchSize) {
      const exportDir = CONFIG.exportPath;
      
      // Create directory if it doesn't exist
      if (!fs.existsSync(exportDir)) {
        fs.mkdirSync(exportDir, { recursive: true });
      }

      const filename = path.join(exportDir, `security_data_${Date.now()}.jsonl`);
      const dataLines = dataStore.mlDataBuffer.map(d => JSON.stringify(d)).join('\n') + '\n';
      
      fs.appendFileSync(filename, dataLines);
      console.log(chalk.gray(`\n💾 Exported ${dataStore.mlDataBuffer.length} data points to ${filename}`));
      
      dataStore.mlDataBuffer = [];
    }
  }

  // ============================================================================
  // DISPLAY FUNCTIONS
  // ============================================================================

  function displaySecurityDashboard(candle, allAnomalies) {
    clearScreen();

    const timestamp = new Date(candle.timestamp).toLocaleString();
    const uptime = Math.floor((Date.now() - streamStartTime) / 1000);
    const uptimeStr = `${Math.floor(uptime / 60)}m ${uptime % 60}s`;

    // Header Info
    console.log(chalk.yellow.bold(`\n⏰ ${timestamp} | Uptime: ${uptimeStr} | Events: ${dataCount}`));
    console.log(chalk.gray('─'.repeat(70)));

    // Price Display
    console.log(chalk.cyan('\n📊 MARKET DATA'));
    console.log(chalk.white(`  Open:   ${chalk.blue(formatPrice(candle.open))}`));
    console.log(chalk.white(`  High:   ${chalk.green(formatPrice(candle.high))}`));
    console.log(chalk.white(`  Low:    ${chalk.red(formatPrice(candle.low))}`));
    console.log(chalk.white(`  Close:  ${chalk.yellow(formatPrice(candle.close))}`));
    console.log(chalk.white(`  Volume: ${chalk.magenta(formatVolume(candle.volume))}`));

    // Security Status
    console.log(chalk.cyan('\n🛡️  SECURITY STATUS'));
    
    if (allAnomalies.length === 0) {
      console.log(chalk.green('  ✓ No threats detected - All systems normal'));
    } else {
      // Group by severity
      const critical = allAnomalies.filter(a => a.severity === 'CRITICAL');
      const high = allAnomalies.filter(a => a.severity === 'HIGH');
      const medium = allAnomalies.filter(a => a.severity === 'MEDIUM');

      if (critical.length > 0) {
        console.log(chalk.red.bold(`  🚨 CRITICAL THREATS: ${critical.length}`));
        critical.forEach(a => {
          console.log(chalk.red(`     ${a.type}: ${a.value}`));
          console.log(chalk.red(`     └─ ${a.details}`));
          console.log(chalk.gray(`        Confidence: ${a.confidence}%`));
        });
      }

      if (high.length > 0) {
        console.log(chalk.yellow(`  ⚠️  HIGH SEVERITY: ${high.length}`));
        high.forEach(a => {
          console.log(chalk.yellow(`     ${a.type}: ${a.value}`));
          console.log(chalk.yellow(`     └─ ${a.details}`));
        });
      }

      if (medium.length > 0) {
        console.log(chalk.blue(`  ℹ️  MEDIUM ALERTS: ${medium.length}`));
        medium.forEach(a => {
          console.log(chalk.blue(`     ${a.type}: ${a.value}`));
        });
      }
    }

    // Statistics
    console.log(chalk.cyan('\n📈 DETECTION STATISTICS'));
    console.log(chalk.white(`  Total Anomalies Detected: ${chalk.yellow(totalAnomaliesDetected)}`));
    console.log(chalk.white(`  Critical Alerts:          ${chalk.red(criticalAlertsCount)}`));
    console.log(chalk.white(`  Data Points Analyzed:     ${chalk.blue(dataCount)}`));
    console.log(chalk.white(`  History Buffer:           ${chalk.magenta(dataStore.priceHistory.length)}/${CONFIG.maxHistory}`));

    console.log(chalk.gray('\n' + '─'.repeat(70)));
    console.log(chalk.gray('Press Ctrl+C to exit and save data'));
  }

  // ============================================================================
  // MAIN DETECTION PIPELINE
  // ============================================================================

  function runSecurityAnalysis(candle, history) {
    const allAnomalies = [];

    // Run all detection algorithms
    allAnomalies.push(...detectFlashLoanExploit(candle, history));
    allAnomalies.push(...detectRugPullSignals(candle, history));
    allAnomalies.push(...detectSandwichAttack(candle, history));
    allAnomalies.push(...detectSmartContractAnomalies(candle, history));
    allAnomalies.push(...detectEconomicExploits(candle, history));
    allAnomalies.push(...predictNetworkCongestion(candle, history));

    // Update statistics
    totalAnomaliesDetected += allAnomalies.length;
    criticalAlertsCount += allAnomalies.filter(a => a.severity === 'CRITICAL').length;

    // Store security events
    if (allAnomalies.length > 0) {
      dataStore.securityEvents.push({
        timestamp: candle.timestamp,
        anomalies: allAnomalies,
        candle: {
          open: candle.open,
          high: candle.high,
          low: candle.low,
          close: candle.close,
          volume: candle.volume
        }
      });
    }

    return allAnomalies;
  }

  // ============================================================================
  // STREAMING SUBSCRIPTION
  // ============================================================================

  console.log(chalk.blue('🚀 Starting security monitoring...'));
  console.log(chalk.gray(`Token: ${CONFIG.tokenAddress}`));
  console.log(chalk.gray(`Export: ${CONFIG.exportData ? 'Enabled' : 'Disabled'}`));
  console.log('');

  const unsubscribe = client.StreamingService.subscribeToOHLCVTokens(
    {
      chain_name: StreamingChain.SOLANA_MAINNET,
      token_addresses: [CONFIG.tokenAddress],
      interval: StreamingInterval.ONE_MINUTE,
      timeframe: StreamingTimeframe.ONE_HOUR,
    },
    {
      next: (data) => {
        // Extract candles
        let candles = [];
        
        if (data && typeof data === 'object') {
          if (data.ohlcvCandlesForToken) {
            candles = Array.isArray(data.ohlcvCandlesForToken) 
              ? data.ohlcvCandlesForToken 
              : [data.ohlcvCandlesForToken];
          } else if (data.data && data.data.ohlcvCandlesForToken) {
            candles = Array.isArray(data.data.ohlcvCandlesForToken) 
              ? data.data.ohlcvCandlesForToken 
              : [data.data.ohlcvCandlesForToken];
          } else if (Array.isArray(data)) {
            candles = data;
          } else if (data.items) {
            candles = data.items;
          } else {
            candles = [data];
          }
        }

        if (candles.length === 0) {
          console.log(chalk.yellow('⚠️ No candles in data batch'));
          return;
        }

        // Process each candle
        candles.forEach((candle) => {
          dataCount++;

          // Add to history
          dataStore.priceHistory.push(candle);
          if (dataStore.priceHistory.length > CONFIG.maxHistory) {
            dataStore.priceHistory.shift();
          }

          // Run security analysis
          const anomalies = runSecurityAnalysis(candle, dataStore.priceHistory.slice(0, -1));

          // Prepare and export ML data
          const mlDataPoint = prepareMLDataPoint(candle, anomalies, dataStore.priceHistory.slice(0, -1));
          exportMLData(mlDataPoint);

          // Display results
          displaySecurityDashboard(candle, anomalies);

          // Critical alert notification
          const criticalAnomalies = anomalies.filter(a => a.severity === 'CRITICAL');
          if (criticalAnomalies.length > 0) {
            console.log(chalk.red.bold('\n🚨 IMMEDIATE ACTION REQUIRED 🚨'));
            console.log(chalk.red('Critical security threats detected. Review immediately.'));
            
            // Log to separate critical events file
            const criticalLogPath = path.join(CONFIG.exportPath, 'critical_events.log');
            const logEntry = `${new Date().toISOString()} - ${JSON.stringify(criticalAnomalies)}\n`;
            fs.appendFileSync(criticalLogPath, logEntry);
          }
        });
      },
      
      error: (error) => {
        console.clear();
        displayHeader();
        console.log(chalk.red('\n✗ Subscription error:'));
        console.log(JSON.stringify(error, null, 2));
        console.log(chalk.yellow('\nTroubleshooting:'));
        console.log('1. Verify your API key has streaming permissions');
        console.log('2. Check token address is valid for Solana');
        console.log('3. Contact support@covalenthq.com for Beta access');
        process.exit(1);
      },
      
      complete: () => {
        console.log(chalk.green("\n✓ Stream completed"));
        saveSessionReport();
        process.exit(0);
      },
    }
  );

  // ============================================================================
  // SESSION REPORTING
  // ============================================================================

  function saveSessionReport() {
    const report = {
      sessionInfo: {
        startTime: new Date(streamStartTime).toISOString(),
        endTime: new Date().toISOString(),
        duration: Date.now() - streamStartTime,
        totalDataPoints: dataCount
      },
      statistics: {
        totalAnomalies: totalAnomaliesDetected,
        criticalAlerts: criticalAlertsCount,
        securityEvents: dataStore.securityEvents.length
      },
      configuration: CONFIG,
      securityEvents: dataStore.securityEvents
    };

    const reportPath = path.join(CONFIG.exportPath, `session_report_${Date.now()}.json`);
    
    if (!fs.existsSync(CONFIG.exportPath)) {
      fs.mkdirSync(CONFIG.exportPath, { recursive: true });
    }
    
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
    console.log(chalk.green(`\n📊 Session report saved: ${reportPath}`));
  }

  // ============================================================================
  // GRACEFUL SHUTDOWN
  // ============================================================================

  process.on('SIGINT', async () => {
    console.log("\n" + chalk.yellow("🛑 Shutting down security monitoring..."));
    
    // Flush remaining ML data
    if (dataStore.mlDataBuffer.length > 0) {
      const filename = path.join(CONFIG.exportPath, `security_data_final_${Date.now()}.jsonl`);
      const dataLines = dataStore.mlDataBuffer.map(d => JSON.stringify(d)).join('\n') + '\n';
      
      if (!fs.existsSync(CONFIG.exportPath)) {
        fs.mkdirSync(CONFIG.exportPath, { recursive: true });
      }
      
      fs.writeFileSync(filename, dataLines);
      console.log(chalk.green(`✓ Saved ${dataStore.mlDataBuffer.length} pending data points`));
    }
    
    // Save session report
    saveSessionReport();
    
    // Display final summary
    console.log(chalk.cyan('\n═══════════════════════════════════════════'));
    console.log(chalk.cyan('  SESSION SUMMARY'));
    console.log(chalk.cyan('═══════════════════════════════════════════'));
    console.log(chalk.white(`  Duration:          ${Math.floor((Date.now() - streamStartTime) / 60000)} minutes`));
    console.log(chalk.white(`  Data Points:       ${dataCount}`));
    console.log(chalk.white(`  Total Anomalies:   ${totalAnomaliesDetected}`));
    console.log(chalk.white(`  Critical Alerts:   ${criticalAlertsCount}`));
    console.log(chalk.white(`  Security Events:   ${dataStore.securityEvents.length}`));
    console.log(chalk.cyan('═══════════════════════════════════════════\n'));
    
    unsubscribe();
    await client.StreamingService.disconnect();
    
    console.log(chalk.green('✓ Shutdown complete. Data saved.'));
    process.exit(0);
  });

  // ============================================================================
  // ADDITIONAL FEATURES: REAL-TIME ALERTS
  // ============================================================================

  /**
   * Optional: Webhook integration for critical alerts
   * Uncomment and configure to send alerts to external systems
   */
  /*
  async function sendWebhookAlert(anomaly) {
    if (anomaly.severity !== 'CRITICAL') return;
    
    try {
      const webhookUrl = process.env.WEBHOOK_URL;
      if (!webhookUrl) return;
      
      const payload = {
        timestamp: new Date().toISOString(),
        token: CONFIG.tokenAddress,
        alert: anomaly,
        action: 'REVIEW_REQUIRED'
      };
      
      await fetch(webhookUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      
      console.log(chalk.gray('✓ Webhook alert sent'));
    } catch (error) {
      console.error(chalk.red('✗ Webhook failed:', error.message));
    }
  }
  */

  // ============================================================================
  // KEEP ALIVE & MONITORING
  // ============================================================================

  // Heartbeat to show system is running
  setInterval(() => {
    const uptime = Math.floor((Date.now() - streamStartTime) / 1000);
    if (dataCount === 0 && uptime > 30) {
      console.log(chalk.gray(`⏳ Waiting for data... (${uptime}s)`));
    }
  }, 30000); // Every 30 seconds

})();