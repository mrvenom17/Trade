import { useEffect, useRef, useState } from 'react';
import { create } from 'zustand';
import { createChart } from 'lightweight-charts';
import './Terminal.css';

// ═══════════════════════════════════════════════════════════════════════════════
// Zustand Store (Day 4 — extended with regime, ToD, trailing stop)
// ═══════════════════════════════════════════════════════════════════════════════

const useStore = create((set) => ({
    marketState: null,
    isStale: false,
    frozenState: null,
    priceHistory: [],
    setMarketState: (state) =>
        set((prev) => {
            const history = [...prev.priceHistory];
            if (state.last_price > 0) {
                let t = Math.round(Date.now() / 1000);
                // lightweight-charts requires strictly ascending timestamps
                if (history.length > 0 && t <= history[history.length - 1].time) {
                    t = history[history.length - 1].time + 1;
                }
                history.push({ time: t, value: state.last_price });
                if (history.length > 2000) history.splice(0, history.length - 2000);
            }
            return { marketState: state, priceHistory: history };
        }),
    setStale: (stale) =>
        set((prev) => ({
            isStale: stale,
            frozenState: stale && !prev.isStale ? prev.marketState : prev.frozenState,
        })),
}));

// ═══════════════════════════════════════════════════════════════════════════════
// WebSocket Connection
// ═══════════════════════════════════════════════════════════════════════════════

function useWebSocket() {
    const { setMarketState, setStale } = useStore();
    const lastUpdateRef = useRef(Date.now());

    useEffect(() => {
        let ws;
        let staleTimer;

        const connect = () => {
            ws = new WebSocket('ws://localhost:8000/ws');
            ws.onmessage = (e) => {
                const data = JSON.parse(e.data);
                setMarketState(data);
                lastUpdateRef.current = Date.now();
                setStale(false);
            };
            ws.onclose = () => { setTimeout(connect, 1000); };
            ws.onerror = () => { ws.close(); };
        };

        connect();
        staleTimer = setInterval(() => {
            if (Date.now() - lastUpdateRef.current > 100) setStale(true);
        }, 50);

        return () => { clearInterval(staleTimer); ws?.close(); };
    }, [setMarketState, setStale]);
}

// ═══════════════════════════════════════════════════════════════════════════════
// TradingView Chart (Day 4 — VPOC line + trailing stop line)
// ═══════════════════════════════════════════════════════════════════════════════

function useLiveChart(containerRef) {
    const chartRef = useRef(null);
    const seriesRef = useRef(null);
    const vpocLineRef = useRef(null);
    const stopLineRef = useRef(null);
    const vaHighLineRef = useRef(null);
    const vaLowLineRef = useRef(null);
    const { priceHistory, marketState } = useStore();

    useEffect(() => {
        if (!containerRef.current) return;
        const chart = createChart(containerRef.current, {
            width: containerRef.current.clientWidth,
            height: 320,
            layout: { background: { color: '#0a0a0f' }, textColor: '#888' },
            grid: {
                vertLines: { color: 'rgba(255,255,255,0.03)' },
                horzLines: { color: 'rgba(255,255,255,0.03)' },
            },
            crosshair: { mode: 0 },
            rightPriceScale: { borderColor: '#333' },
            timeScale: { borderColor: '#333', timeVisible: true },
        });
        const series = chart.addLineSeries({
            color: '#00e5ff', lineWidth: 1.5, priceLineVisible: false,
        });
        chartRef.current = chart;
        seriesRef.current = series;
        const ro = new ResizeObserver(() => {
            chart.applyOptions({ width: containerRef.current.clientWidth });
        });
        ro.observe(containerRef.current);
        return () => { ro.disconnect(); chart.remove(); };
    }, [containerRef]);

    useEffect(() => {
        if (seriesRef.current && priceHistory.length > 0) {
            seriesRef.current.setData(priceHistory);
        }
    }, [priceHistory]);

    // VPOC line (Day 2)
    useEffect(() => {
        if (!seriesRef.current || !marketState?.vpoc_level) return;
        const vpoc = marketState.vpoc_level;
        if (vpocLineRef.current) seriesRef.current.removePriceLine(vpocLineRef.current);
        vpocLineRef.current = seriesRef.current.createPriceLine({
            price: vpoc, color: '#ff9800', lineWidth: 1,
            lineStyle: 2, axisLabelVisible: true, title: 'VPOC',
        });
    }, [marketState?.vpoc_level]);

    // Day 4: Trailing stop line (dashed red)
    useEffect(() => {
        if (!seriesRef.current) return;
        const stop = marketState?.trailing_stop;
        if (!stop || stop <= 0) {
            if (stopLineRef.current) {
                seriesRef.current.removePriceLine(stopLineRef.current);
                stopLineRef.current = null;
            }
            return;
        }
        if (stopLineRef.current) seriesRef.current.removePriceLine(stopLineRef.current);
        stopLineRef.current = seriesRef.current.createPriceLine({
            price: stop, color: '#ff1744', lineWidth: 1,
            lineStyle: 1, axisLabelVisible: true, title: 'STOP',
        });
    }, [marketState?.trailing_stop]);

    // Day 4: Value Area High/Low lines (thin, dotted, purple)
    useEffect(() => {
        if (!seriesRef.current) return;
        const vaH = marketState?.value_area_high;
        const vaL = marketState?.value_area_low;
        if (vaHighLineRef.current) {
            seriesRef.current.removePriceLine(vaHighLineRef.current);
            vaHighLineRef.current = null;
        }
        if (vaLowLineRef.current) {
            seriesRef.current.removePriceLine(vaLowLineRef.current);
            vaLowLineRef.current = null;
        }
        if (vaH && vaH > 0) {
            vaHighLineRef.current = seriesRef.current.createPriceLine({
                price: vaH, color: 'rgba(156,39,176,0.5)', lineWidth: 1,
                lineStyle: 3, axisLabelVisible: false, title: 'VAH',
            });
        }
        if (vaL && vaL > 0) {
            vaLowLineRef.current = seriesRef.current.createPriceLine({
                price: vaL, color: 'rgba(156,39,176,0.5)', lineWidth: 1,
                lineStyle: 3, axisLabelVisible: false, title: 'VAL',
            });
        }
    }, [marketState?.value_area_high, marketState?.value_area_low]);
}

// ═══════════════════════════════════════════════════════════════════════════════
// UI Sub-components
// ═══════════════════════════════════════════════════════════════════════════════

function ScoreGauge({ score }) {
    const pct = Math.min(100, Math.max(0, score || 0));
    const triggered = pct > 75;
    return (
        <div className="score-gauge">
            <div className="score-label">MSLE Score</div>
            <div className="score-bar">
                <div className="score-fill" style={{
                    width: `${pct}%`,
                    background: triggered ? '#ff1744' : pct > 50 ? '#ff9800' : '#00e5ff',
                }} />
                <div className="score-threshold" />
            </div>
            <div className="score-value">{pct.toFixed(1)}</div>
        </div>
    );
}

// Day 4: Regime Panel — prominent top-center badge
function RegimePanel({ regime, er }) {
    const regimeColors = {
        TREND: '#00e676',
        RANGE: '#2979ff',
        TRANSITION: '#ffc107',
        DEAD: '#ff1744',
    };
    const regimeIcons = {
        TREND: '📈',
        RANGE: '↔️',
        TRANSITION: '⏳',
        DEAD: '💀',
    };
    const name = regime || 'UNKNOWN';
    const color = regimeColors[name] || '#666';
    const icon = regimeIcons[name] || '❓';

    return (
        <div className="regime-panel" style={{ borderColor: color }}>
            <div className="regime-icon">{icon}</div>
            <div className="regime-name" style={{ color }}>{name}</div>
            <div className="regime-er">ER: {(er || 0).toFixed(3)}</div>
        </div>
    );
}

// Day 4: ToD Clock
function ToDClock({ session, sessionName }) {
    const sessionConfig = {
        ACTIVE: { icon: '✅', color: '#00e676', label: 'ACTIVE' },
        CAUTION: { icon: '⚠️', color: '#ffc107', label: 'CAUTION' },
        DEAD_ZONE: { icon: '🔒', color: '#ff1744', label: 'LOCKED' },
    };
    const cfg = sessionConfig[session] || sessionConfig.ACTIVE;

    return (
        <div className="tod-clock" style={{ borderColor: cfg.color }}>
            <span className="tod-icon">{cfg.icon}</span>
            <span className="tod-label" style={{ color: cfg.color }}>{cfg.label}</span>
            <span className="tod-session-name">{sessionName || '—'}</span>
        </div>
    );
}

function ShadowBookPanel({ state, entryPrice, positionSize, trailingStop }) {
    const labels = { FLAT: '🔵', IN_FLIGHT: '🟡', LONG: '🟢', SHORT: '🔴' };
    const icon = labels[state] || '⚪';
    const displaySize = positionSize > 0 ? `${positionSize.toFixed(4)} BTC` : '';

    return (
        <div className="shadow-book-panel">
            <div className="panel-title">Shadow Book</div>
            <div className={`shadow-state shadow-${(state || 'FLAT').toLowerCase()}`}>
                {icon} {state || 'FLAT'}
            </div>
            {(state === 'LONG' || state === 'SHORT') && (
                <div className="position-details">
                    <div>Entry: ${entryPrice?.toFixed(2) || '—'}</div>
                    <div>Size: {displaySize}</div>
                    {trailingStop > 0 && (
                        <div className="trailing-stop-display">
                            Stop: ${trailingStop.toFixed(2)}
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}

function BreakerPanel({ failedProbes, tradeLocked, sessionPnl }) {
    const strikes = failedProbes || 0;
    const maxStrikes = 2;
    const color = strikes === 0 ? '#00e676' : strikes === 1 ? '#ff9800' : '#ff1744';

    return (
        <div className="breaker-panel">
            <div className="panel-title">Risk Breaker</div>
            <div className="strikes-display" style={{ color }}>
                Strikes: {strikes}/{maxStrikes}
            </div>
            <div className="strike-dots">
                {Array.from({ length: maxStrikes }, (_, i) => (
                    <div key={i} className={`strike-dot ${i < strikes ? 'struck' : ''}`}
                        style={{ background: i < strikes ? color : '#333' }} />
                ))}
            </div>
            <div className="session-pnl" style={{
                color: sessionPnl >= 0 ? '#00e676' : '#ff1744'
            }}>
                PnL: {sessionPnl >= 0 ? '+' : ''}{(sessionPnl || 0).toFixed(4)}
            </div>
            {tradeLocked === 1 && (
                <div className="locked-badge">SESSION LOCKED</div>
            )}
        </div>
    );
}

// ═══════════════════════════════════════════════════════════════════════════════
// Terminal (Main Component — Day 4)
// ═══════════════════════════════════════════════════════════════════════════════

export default function Terminal() {
    useWebSocket();
    const chartContainerRef = useRef(null);
    useLiveChart(chartContainerRef);

    const { marketState, isStale, frozenState } = useStore();
    const display = isStale && frozenState ? frozenState : marketState;
    const isTradeLocked = display?.trade_locked === 1;

    const staleReason =
        isTradeLocked ? 'SESSION LOCKED: MAX DRAWDOWN REACHED' :
            isStale
                ? display?.book_status === 1 ? 'LOCKED: SEQ_GAP'
                    : display?.book_status === 3 ? 'LOCKED: STALE DATA'
                        : 'LOCKED: NO DATA'
                : null;

    return (
        <div className="terminal-root">
            {/* Day 3: Red lockout overlay */}
            {isTradeLocked && (
                <div className="lockout-overlay">
                    <div className="lockout-text">
                        ⛔ SESSION LOCKED: MAX DRAWDOWN REACHED
                    </div>
                </div>
            )}

            {/* Day 1: Gray STALE overlay */}
            {isStale && !isTradeLocked && (
                <div className="stale-overlay">
                    <div className="stale-badge">{staleReason}</div>
                </div>
            )}

            {/* Header */}
            <div className="terminal-header">
                <span className="header-title">MSLE v2 — Day 4: Regime Matrix</span>
                <span className={`conn-status ${isStale ? 'disconnected' : 'connected'}`}>
                    {isStale ? '● OFFLINE' : '● LIVE'}
                </span>
            </div>

            {/* Day 4: Strategy Bar (Regime + ToD) */}
            <div className="strategy-bar">
                <RegimePanel
                    regime={display?.regime_name}
                    er={display?.efficiency_ratio}
                />
                <ToDClock
                    session={display?.tod_session_name}
                    sessionName={display?.tod_session_name}
                />
            </div>

            {/* Main Layout */}
            <div className="terminal-body">
                {/* Chart */}
                <div className="chart-container" ref={chartContainerRef} />

                {/* Sidebar */}
                <div className="data-sidebar">
                    <ScoreGauge score={display?.msle_score} />

                    <ShadowBookPanel
                        state={display?.shadow_state_name}
                        entryPrice={display?.entry_price}
                        positionSize={display?.position_size}
                        trailingStop={display?.trailing_stop || 0}
                    />

                    <BreakerPanel
                        failedProbes={display?.failed_probes}
                        tradeLocked={display?.trade_locked}
                        sessionPnl={display?.session_pnl}
                    />

                    <div className="metric-group">
                        <div className="metric-row">
                            <span className="metric-label">PIC Regime</span>
                            <span className={`metric-value regime-${(display?.pic_regime_name || '').toLowerCase()}`}>
                                {display?.pic_regime_name || '—'}
                            </span>
                        </div>
                        <div className="metric-row">
                            <span className="metric-label">EWMA Vol</span>
                            <span className="metric-value">
                                {display?.ewma_vol != null ? display.ewma_vol.toFixed(8) : '—'}
                                <span className={`vol-badge ${display?.vol_state_name === 'EXPANDING' ? 'expanding' : 'compressing'}`}>
                                    {display?.vol_state_name || '—'}
                                </span>
                            </span>
                        </div>
                        <div className="metric-row">
                            <span className="metric-label">VPOC Level</span>
                            <span className="metric-value vpoc">{display?.vpoc_level?.toFixed(0) || '—'}</span>
                        </div>
                        <div className="metric-row">
                            <span className="metric-label">OFI</span>
                            <span className="metric-value">{display?.ofi?.toFixed(4) || '—'}</span>
                        </div>
                        <div className="metric-row">
                            <span className="metric-label">Vol Velocity</span>
                            <span className="metric-value">{display?.volume_velocity?.toFixed(6) || '—'}</span>
                        </div>
                        <div className="metric-row">
                            <span className="metric-label">Book Status</span>
                            <span className={`metric-value ${display?.book_status === 0 ? 'status-ok' : 'status-bad'}`}>
                                {display?.book_status === 0 ? 'OK' : display?.book_status === 1 ? 'SEQ_GAP' : 'STALE'}
                            </span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
}
