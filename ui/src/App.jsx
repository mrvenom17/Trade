import React, { useEffect, useRef, useState } from 'react';
import { createChart } from 'lightweight-charts';
import './App.css';

const App = () => {
    const chartContainerRef = useRef();
    const chartRef = useRef(null);
    const seriesRef = useRef(null);

    const [price, setPrice] = useState(0);
    const [regime, setRegime] = useState('NORMAL');
    const [msle, setMsle] = useState(0);
    const [symbol, setSymbol] = useState('BTCUSDT');
    const [fatalState, _setFatalState] = useState(null);
    const fatalStateRef = useRef(null);

    const setFatalState = (state) => {
        fatalStateRef.current = state;
        _setFatalState(state);
    };

    // New Calculations & Position States
    const [allSymbols, setAllSymbols] = useState([]);
    const [vpoc, setVpoc] = useState(0);
    const [ewmaVol, setEwmaVol] = useState(0);
    const [volState, setVolState] = useState('UNKNOWN');
    const [trailingStop, setTrailingStop] = useState(0);
    const [vh, setVh] = useState(0);
    const [vl, setVl] = useState(0);
    const [sessionPnl, setSessionPnl] = useState(0);
    const [positionSize, setPositionSize] = useState(0);
    const [entryPrice, setEntryPrice] = useState(0);
    const [amount, setAmount] = useState(1000);
    const wsRef = useRef(null);

    // Init Chart
    useEffect(() => {
        const handleResize = () => {
            if (chartRef.current && chartContainerRef.current) {
                chartRef.current.applyOptions({
                    width: chartContainerRef.current.clientWidth,
                    height: chartContainerRef.current.clientHeight,
                });
            }
        };

        const chart = createChart(chartContainerRef.current, {
            layout: {
                background: { color: '#131722' },
                textColor: '#d1d4dc',
            },
            grid: {
                vertLines: { color: '#1f2933' },
                horzLines: { color: '#1f2933' },
            },
            timeScale: {
                timeVisible: true,
                secondsVisible: true,
                borderColor: '#1f2933'
            },
            rightPriceScale: {
                borderColor: '#1f2933'
            }
        });

        chartRef.current = chart;

        const lineSeries = chart.addLineSeries({
            color: '#2962FF',
            lineWidth: 2,
            crosshairMarkerVisible: true,
            crosshairMarkerRadius: 4,
            crosshairMarkerBorderColor: '#fff',
            crosshairMarkerBackgroundColor: '#2962FF',
        });
        seriesRef.current = lineSeries;

        window.addEventListener('resize', handleResize);

        return () => {
            window.removeEventListener('resize', handleResize);
            chart.remove();
        };
    }, []);

    // Fetch Binance Symbols
    useEffect(() => {
        fetch('https://api.binance.com/api/v3/exchangeInfo')
            .then(res => res.json())
            .then(data => {
                const syms = data.symbols
                    .filter(s => s.status === 'TRADING')
                    .map(s => s.symbol);
                setAllSymbols(syms);
            })
            .catch(console.error);
    }, []);

    // Websocket Connection
    useEffect(() => {
        let ws;
        let reconnectTimer;
        let isMounted = true;

        const connectWS = () => {
            ws = new WebSocket('ws://localhost:8000/ws');

            ws.onopen = () => {
                console.log('WS Connected for ' + symbol);
            };

            ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);

                    if (data.type === "market_update" && data.payload) {
                        const payload = data.payload;

                        // Check for critical states
                        if (payload.book_status === 3) {
                            setFatalState('DATA_STALE');
                            return; // Freeze renders
                        } else if (payload.net_degraded) {
                            setFatalState('LATENCY_CRITICAL');
                            return; // Freeze renders
                        } else {
                            if (fatalStateRef.current !== 'GHOST_FILL_HALT') {
                                setFatalState(null);
                            }
                        }

                        const p = payload.last_price;
                        setPrice(p);

                        // Mapping PIC regime byte to text
                        const rMap = { 0: 'STABLE', 1: 'TREND', 2: 'RANGE', 3: 'CHAOS' };
                        setRegime(rMap[payload.pic_regime] || 'UNKNOWN');

                        // Calculations
                        setVpoc(payload.vpoc_level || 0);
                        setEwmaVol(payload.ewma_vol || 0);
                        setVolState(payload.vol_state_name || 'UNKNOWN');
                        setTrailingStop(payload.trailing_stop_level || 0);
                        setVh(payload.value_area_high || 0);
                        setVl(payload.value_area_low || 0);
                        setSessionPnl(payload.session_pnl || 0);
                        setPositionSize(payload.position_size || 0);
                        setEntryPrice(payload.entry_price || 0);

                        // Push to chart
                        if (seriesRef.current && p > 0) {
                            const timeStr = new Date().getTime() / 1000;
                            seriesRef.current.update({ time: timeStr, value: p });
                        }
                    } else if (data.type === "msle_update" && data.payload) {
                        if (fatalStateRef.current) return;
                        setMsle(data.payload.msle_score);
                    }
                } catch (e) { }
            };

            ws.onclose = () => {
                if (!isMounted) return;
                console.log('WS Disconnected. Possibly GHOST_FILL_HALT.');
                setFatalState('GHOST_FILL_HALT');
                reconnectTimer = setTimeout(connectWS, 2000);
            };

            wsRef.current = ws;
        };

        connectWS();

        return () => {
            isMounted = false;
            if (wsRef.current) wsRef.current.close();
            clearTimeout(reconnectTimer);
        };
    }, [symbol]);

    const sendTradeCommand = (action) => {
        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify({
                action,
                amount,
                symbol,
                price
            }));
        }
    };

    const getRegimeColor = () => {
        if (regime === 'TREND') return '#00E676';
        if (regime === 'RANGE') return '#FFEA00';
        if (regime === 'CHAOS') return '#FF1744';
        return '#2962FF';
    };

    const renderOverlay = () => {
        if (!fatalState) return null;
        let overlayClass = "overlay ";
        let title = "";
        let desc = "";

        if (fatalState === 'LATENCY_CRITICAL') {
            overlayClass += "latency-critical";
            title = "LATENCY CRITICAL";
            desc = "System latency breached acceptable bounds. Halting execution.";
        } else if (fatalState === 'GHOST_FILL_HALT') {
            overlayClass += "ghost-fill-halt";
            title = "SYSTEM HALTED: GHOST FILL DETECTED";
            desc = "C++ Suicide Pact Triggered. Ambiguous network state.";
        } else if (fatalState === 'DATA_STALE') {
            overlayClass += "data-stale";
            title = "DATA STALE";
            desc = "Data feed decoupled. Waiting for snapshot rebuild.";
        }

        return (
            <div className={overlayClass}>
                <div className="overlay-content">
                    <h1>{title}</h1>
                    <p>{desc}</p>
                </div>
            </div>
        );
    };

    return (
        <div className="dashboard">
            {renderOverlay()}
            {/* Header */}
            <div className="top-bar">
                <div className="branding">
                    <h2>MSLE v2</h2>
                    <span className="badge crypto-only">Crypto Native</span>
                </div>

                <div className="top-stats">
                    <div className="stat-box">
                        <label>Symbol</label>
                        <input
                            list="symbol-opts"
                            value={symbol}
                            onChange={(e) => setSymbol(e.target.value.toUpperCase())}
                            className="symbol-select"
                            placeholder="Search symbol..."
                        />
                        <datalist id="symbol-opts">
                            {allSymbols.map(s => <option key={s} value={s} />)}
                        </datalist>
                    </div>
                    <div className="stat-box">
                        <label>Price</label>
                        <span className="price-val" style={{ color: getRegimeColor() }}>
                            ${price > 0 ? price.toFixed(2) : '---'}
                        </span>
                    </div>
                    <div className="stat-box">
                        <label>MSLE Score</label>
                        <span>{msle.toFixed(1)}</span>
                    </div>
                    <div className="stat-box">
                        <label>Regime</label>
                        <span style={{ color: getRegimeColor() }}>{regime}</span>
                    </div>
                </div>
            </div>

            {/* Main Content Area */}
            <div className="main-content">
                {/* Chart */}
                <div className="chart-wrapper" ref={chartContainerRef}></div>

                {/* Side Panel for Orders */}
                <div className="side-panel">
                    <div className="panel-header">Calculations</div>
                    <div className="calc-box">
                        <div className="calc-row"><span>VPOC</span><span>{vpoc.toFixed(2)}</span></div>
                        <div className="calc-row"><span>EWMA Vol</span><span>{ewmaVol.toFixed(4)}</span></div>
                        <div className="calc-row"><span>Vol State</span><span>{volState}</span></div>
                        <div className="calc-row"><span>Trail Stop</span><span>{trailingStop.toFixed(2)}</span></div>
                        <div className="calc-row"><span>Val Area H/L</span><span>{vh.toFixed(2)} / {vl.toFixed(2)}</span></div>
                        <div className="calc-row"><span>Pos Size</span><span>{positionSize.toFixed(4)}</span></div>
                        <div className="calc-row"><span>Entry Px</span><span>{entryPrice > 0 ? entryPrice.toFixed(2) : '-'}</span></div>
                        <div className="calc-row"><span>Session PnL</span><span style={{ color: sessionPnl >= 0 ? '#00E676' : '#FF1744' }}>{sessionPnl.toFixed(2)}</span></div>
                    </div>

                    <div className="panel-header">Execution</div>

                    <div className="order-box">
                        <div className="input-group">
                            <label>Amount (USDT)</label>
                            <input type="number" value={amount} onChange={e => setAmount(Number(e.target.value))} />
                        </div>

                        <div className="input-group">
                            <label>Take Profit (%)</label>
                            <input type="number" defaultValue="2.5" step="0.1" />
                        </div>

                        <div className="input-group">
                            <label>Stop Loss (%)</label>
                            <input type="number" defaultValue="1.0" step="0.1" />
                        </div>

                        <div className="action-buttons">
                            <button className="btn buy" onClick={() => sendTradeCommand('LONG')}>LONG</button>
                            <button className="btn sell" onClick={() => sendTradeCommand('SHORT')}>SHORT</button>
                        </div>

                        <hr className="divider" />
                        <button className="btn flatten" onClick={() => sendTradeCommand('FLATTEN')}>FLATTEN ALL</button>
                    </div>
                </div>
            </div>
        </div>
    );
};

export default App;
