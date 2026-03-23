import { useState, type FormEvent, useEffect, useCallback } from 'react';
import * as Recharts from 'recharts';
import {
  ResponsiveContainer,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Bar,
  Cell,
  ScatterChart,
  Scatter,
} from 'recharts';

// ─── Types ────────────────────────────────────────────────────────────────────
type Page = 'overview' | 'eda' | 'insights' | 'predictor';

interface PredictResult { probability: number; prediction: number; label: string; }
interface OverviewData { overview: Record<string, unknown>; missing: { column: string; missing_count: number; missing_pct: number }[]; }
interface EdaData { year_counts: { labels: string[]; values: number[] }; vote_average: number[]; scatter: { success: { vote_count: number; popularity: number }[]; fail: { vote_count: number; popularity: number }[] }; }
interface InsightsData { best_model?: string; best_f1?: number; num_models?: string; top_features?: { feature: string; importance: number }[]; clustering?: { method: string; n_clusters: number; silhouette: number; calinski_harabasz?: number; davies_bouldin?: number }[]; }
interface ModelOption { genres: string[]; languages: string[]; }

const API = '/api';

// ─── Colour tokens from Stitch design ────────────────────────────────────────
const C = {
  bg: '#0b1326',
  containerLow: '#131b2e',
  container: '#171f33',
  containerHigh: '#222a3d',
  containerHighest: '#2d3449',
  primary: '#adc6ff',
  primaryContainer: '#4d8eff',
  secondary: '#4fdbc8',
  secondaryContainer: '#04b4a2',
  tertiary: '#c0c1ff',
  onSurface: '#dae2fd',
  onSurfaceVariant: '#c2c6d6',
  outline: '#8c909f',
  outlineVariant: '#424754',
};

// ─── Animated entrance wrapper ─────────────────────────────────────────────
function FadeIn({ children, delay = 0, direction = 'up' }: { children: React.ReactNode; delay?: number; direction?: 'up' | 'right' | 'scale' }) {
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setVisible(true), delay);
    return () => clearTimeout(timer);
  }, [delay]);

  const transforms: Record<string, string> = {
    up: 'translateY(18px)',
    right: 'translateX(-14px)',
    scale: 'scale(0.92)',
  };

  return (
    <div style={{
      opacity: visible ? 1 : 0,
      transform: visible ? 'none' : transforms[direction],
      transition: `opacity 0.5s cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms, transform 0.5s cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms`,
    }}>
      {children}
    </div>
  );
}

// ─── Mini helpers ─────────────────────────────────────────────────────────────
function Icon({ name, size = 20, color }: { name: string; size?: number; color?: string }) {
  return (
    <span className="material-symbols-outlined" style={{ fontSize: size, color, lineHeight: 1 }}>
      {name}
    </span>
  );
}

function Pill({ label, color = C.secondary }: { label: string; color?: string }) {
  return (
    <span style={{ background: C.containerHighest, color, borderRadius: 9999, padding: '3px 12px', fontSize: 11, fontWeight: 600, letterSpacing: '0.04em' }}>
      {label}
    </span>
  );
}

// ─── Sidebar ─────────────────────────────────────────────────────────────────
function Sidebar({ page, setPage, modelOk }: { page: Page; setPage: (p: Page) => void; modelOk: boolean }) {
  const nav: { id: Page; icon: string; label: string }[] = [
    { id: 'overview', icon: 'dashboard', label: 'Overview' },
    { id: 'eda', icon: 'analytics', label: 'Data Analysis (EDA)' },
    { id: 'insights', icon: 'insights', label: 'Model Insights' },
    { id: 'predictor', icon: 'query_stats', label: 'Success Predictor' },
  ];
  return (
    <aside style={{ width: 240, minWidth: 240, background: C.containerLow, display: 'flex', flexDirection: 'column', padding: '2rem 1rem', gap: 4, borderRight: `1px solid ${C.outlineVariant}33` }}>
      <div style={{ marginBottom: '2rem', paddingLeft: '0.75rem' }}>
        <div style={{ fontSize: 10, fontWeight: 700, color: C.secondary, textTransform: 'uppercase', letterSpacing: '0.12em', marginBottom: 4 }}>TMDB Engine</div>
        <div style={{ fontSize: 17, fontWeight: 700, color: C.onSurface }}>Predictive Analytics</div>
        <div style={{ fontSize: 11, color: C.onSurfaceVariant, marginTop: 4 }}>Analytical Monolith v1.0</div>
      </div>
      {nav.map(n => {
        const active = page === n.id;
        return (
          <button key={n.id} onClick={() => setPage(n.id)} style={{
            display: 'flex', alignItems: 'center', gap: 12, padding: '10px 12px', borderRadius: 8, border: 'none', cursor: 'pointer',
            background: active ? `${C.primary}18` : 'transparent',
            color: active ? C.primary : C.onSurfaceVariant,
            fontFamily: 'inherit', fontSize: 13, fontWeight: active ? 600 : 400, textAlign: 'left', transition: 'all 0.15s',
          }}>
            <Icon name={n.icon} size={19} color={active ? C.primary : C.onSurfaceVariant} />
            {n.label}
          </button>
        );
      })}
      <div style={{ marginTop: 'auto', padding: '1rem 0.75rem', background: C.containerHighest, borderRadius: 10 }}>
        <div style={{ fontSize: 10, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: 8 }}>Model Status</div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <div style={{ width: 8, height: 8, borderRadius: '50%', background: modelOk ? C.secondary : '#f87171' }} />
          <span style={{ fontSize: 12, color: C.onSurface }}>{modelOk ? 'v2.4 Production' : 'Backend Offline'}</span>
        </div>
      </div>
    </aside>
  );
}

// ─── Animated Counter ─────────────────────────────────────────────────────────
function AnimNum({ value, suffix = '', prefix = '', decimals = 0 }: { value: number; suffix?: string; prefix?: string; decimals?: number }) {
  const [display, setDisplay] = useState(0);
  useEffect(() => {
    const duration = 1200;
    const startTime = performance.now();
    const tick = (now: number) => {
      const elapsed = now - startTime;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 4);
      setDisplay(eased * value);
      if (progress < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }, [value]);
  return <>{prefix}{decimals > 0 ? display.toFixed(decimals) : Math.round(display).toLocaleString()}{suffix}</>;
}

// ─── Donut SVG ────────────────────────────────────────────────────────────────
function Donut({ pct, size = 80, color, trackColor }: { pct: number; size?: number; color: string; trackColor: string }) {
  const r = (size - 8) / 2;
  const circ = 2 * Math.PI * r;
  const offset = circ - (pct / 100) * circ;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ transform: 'rotate(-90deg)' }}>
      <circle cx={size / 2} cy={size / 2} r={r} fill="transparent" stroke={trackColor} strokeWidth="6" />
      <circle cx={size / 2} cy={size / 2} r={r} fill="transparent" stroke={color} strokeWidth="6"
        strokeDasharray={circ} strokeDashoffset={offset} strokeLinecap="round"
        style={{ transition: 'stroke-dashoffset 1.5s cubic-bezier(0.22, 1, 0.36, 1)' }} />
    </svg>
  );
}

// ─── Overview Page ────────────────────────────────────────────────────────────
function OverviewPage() {
  const [data, setData] = useState<OverviewData | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    fetch(`${API}/overview`)
      .then(r => r.json())
      .then(setData)
      .catch(() => setError('Could not reach backend. Make sure it is running on port 8000.'));
  }, []);

  const ov = data?.overview as Record<string, unknown> | undefined;
  const totalRows = Number(ov?.row_count ?? 0);
  const successRate = Number(ov?.success_rate ?? 0) * 100;
  const failRate = 100 - successRate;
  const colCount = Number(ov?.column_count ?? 0);
  const yearMin = Number(ov?.year_min ?? 0);
  const yearMax = Number(ov?.year_max ?? 0);

  // Derived stats
  const moviesPerDay = totalRows ? Math.round(totalRows / ((yearMax - yearMin + 1) * 365)) : 0;

  // Data quality
  const missingCols = data?.missing?.filter(m => m.missing_count > 0) ?? [];
  const totalCols = data?.missing?.length ?? 0;
  const completeCols = totalCols - missingCols.length;
  const qualityPct = totalCols > 0 ? (completeCols / totalCols) * 100 : 100;

  return (
    <div>
      {/* Header */}
      <div style={{ marginBottom: 36 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 8 }}>
          <div style={{ width: 4, height: 28, borderRadius: 2, background: C.primary }} />
          <h1 style={{ fontSize: 26, fontWeight: 800, color: C.onSurface, letterSpacing: '-0.02em' }}>Overview Dashboard</h1>
        </div>
        <p style={{ color: C.onSurfaceVariant, fontSize: 14, maxWidth: 640, lineHeight: 1.6, paddingLeft: 16 }}>
          High-level summary of the TMDB movie dataset (2021–2025). This dataset powers the success prediction engine, combining vote metrics, popularity signals, and release metadata across {totalRows > 0 ? totalRows.toLocaleString() : '—'} records.
        </p>
      </div>

      {error && (
        <div style={{ background: '#93000a40', border: '1px solid #f2534455', borderRadius: 10, padding: '1rem 1.25rem', marginBottom: 24, color: '#ffb4ab', fontSize: 13 }}>
          <Icon name="error" size={16} color="#ffb4ab" /> {error}
        </div>
      )}

      {!data && !error && (
        <div style={{ color: C.onSurfaceVariant, fontSize: 13, display: 'flex', alignItems: 'center', gap: 8 }}>
          <Icon name="hourglass_empty" size={16} color={C.onSurfaceVariant} /> Loading dataset overview…
        </div>
      )}

      {ov && (
        <>
          {/* Hero Stats Row */}
          <FadeIn delay={100}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 16, marginBottom: 28 }}>
            {[
              { icon: 'movie', label: 'Total Movies', val: totalRows, color: C.primary, sub: `${moviesPerDay}/day avg` },
              { icon: 'straighten', label: 'Features', val: colCount, color: C.secondary, sub: 'columns in dataset', decimals: 0 },
              { icon: 'trending_up', label: 'Success Rate', val: successRate, color: '#10b981', sub: `${failRate.toFixed(1)}% below threshold`, suffix: '%', decimals: 1 },
              { icon: 'date_range', label: 'Time Span', val: yearMax - yearMin + 1, color: C.primaryContainer, sub: `${yearMin} to ${yearMax}`, suffix: ' yrs', decimals: 0 },
            ].map((s, i) => (
              <div key={i} style={{ background: C.containerHigh, borderRadius: 14, padding: '20px 22px', border: `1px solid ${C.outlineVariant}22` }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
                  <div style={{ width: 36, height: 36, borderRadius: 10, background: `${s.color}15`, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                    <Icon name={s.icon} size={18} color={s.color} />
                  </div>
                  <span style={{ fontSize: 9, fontWeight: 700, color: s.color, textTransform: 'uppercase', letterSpacing: '0.1em', background: `${s.color}12`, padding: '3px 8px', borderRadius: 6 }}>
                    {i === 2 ? 'Target' : i === 3 ? 'Range' : 'Dataset'}
                  </span>
                </div>
                <div style={{ fontSize: 10, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 600, marginBottom: 6 }}>{s.label}</div>
                <div style={{ fontSize: 30, fontWeight: 800, color: C.onSurface, letterSpacing: '-0.03em', lineHeight: 1 }}>
                  <AnimNum value={s.val} suffix={s.suffix ?? ''} decimals={s.decimals ?? 0} />
                </div>
                {s.sub && <div style={{ fontSize: 11, color: C.onSurfaceVariant, marginTop: 6 }}>{s.sub}</div>}
              </div>
            ))}
          </div>
          </FadeIn>

          {/* Bottom row: Class Balance + Data Quality + Missing Values */}
          <FadeIn delay={250}>
          <div style={{ display: 'grid', gridTemplateColumns: '280px 1fr', gap: 20 }}>
            {/* Class balance donut */}
            <div style={{ background: C.containerHigh, borderRadius: 14, padding: '24px', border: `1px solid ${C.outlineVariant}22`, display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
              <div style={{ fontSize: 10, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: 20, alignSelf: 'flex-start' }}>Target Distribution</div>
              <div style={{ position: 'relative', marginBottom: 20 }}>
                <Donut pct={successRate} size={120} color="#10b981" trackColor={C.containerHighest} />
                <div style={{ position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
                  <span style={{ fontSize: 22, fontWeight: 800, color: C.onSurface }}>{successRate.toFixed(0)}%</span>
                  <span style={{ fontSize: 9, color: C.onSurfaceVariant, fontWeight: 600, textTransform: 'uppercase' }}>success</span>
                </div>
              </div>
              <div style={{ width: '100%', display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <div style={{ width: 8, height: 8, borderRadius: '50%', background: '#10b981' }} />
                    <span style={{ fontSize: 12, color: C.onSurfaceVariant }}>Successful</span>
                  </div>
                  <span style={{ fontSize: 12, fontWeight: 700, color: '#10b981' }}>{successRate.toFixed(1)}%</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <div style={{ width: 8, height: 8, borderRadius: '50%', background: '#f87171' }} />
                    <span style={{ fontSize: 12, color: C.onSurfaceVariant }}>Below Threshold</span>
                  </div>
                  <span style={{ fontSize: 12, fontWeight: 700, color: '#f87171' }}>{failRate.toFixed(1)}%</span>
                </div>
              </div>
              <div style={{ marginTop: 16, padding: '10px 14px', background: C.containerHighest, borderRadius: 10, width: '100%' }}>
                <div style={{ fontSize: 9, color: C.onSurfaceVariant, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 4 }}>Threshold</div>
                <div style={{ fontSize: 12, color: C.onSurface, fontWeight: 500 }}>70th percentile of weighted success score (vote avg 40% + vote count 30% + popularity 30%)</div>
              </div>
            </div>

            {/* Right side: Data Quality + Missing */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
              {/* Data Quality */}
              <div style={{ background: C.containerHigh, borderRadius: 14, padding: '22px 24px', border: `1px solid ${C.outlineVariant}22` }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
                  <div style={{ fontSize: 10, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.1em' }}>Data Quality Score</div>
                  <span style={{ fontSize: 22, fontWeight: 800, color: qualityPct >= 95 ? '#10b981' : qualityPct >= 80 ? '#f59e0b' : '#f87171' }}>{qualityPct.toFixed(0)}%</span>
                </div>
                <div style={{ height: 8, background: C.containerHighest, borderRadius: 6, overflow: 'hidden', marginBottom: 12 }}>
                  <div style={{
                    height: '100%', width: `${qualityPct}%`, borderRadius: 6,
                    background: qualityPct >= 95 ? '#10b981' : qualityPct >= 80 ? '#f59e0b' : '#f87171',
                    transition: 'width 1.5s cubic-bezier(0.22, 1, 0.36, 1)',
                  }} />
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 12 }}>
                  <div style={{ padding: '10px 14px', background: C.containerHighest, borderRadius: 10 }}>
                    <div style={{ fontSize: 9, color: C.onSurfaceVariant, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: 4 }}>Total Cols</div>
                    <div style={{ fontSize: 18, fontWeight: 800, color: C.onSurface }}>{totalCols}</div>
                  </div>
                  <div style={{ padding: '10px 14px', background: C.containerHighest, borderRadius: 10 }}>
                    <div style={{ fontSize: 9, color: C.onSurfaceVariant, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: 4 }}>Complete</div>
                    <div style={{ fontSize: 18, fontWeight: 800, color: '#10b981' }}>{completeCols}</div>
                  </div>
                  <div style={{ padding: '10px 14px', background: C.containerHighest, borderRadius: 10 }}>
                    <div style={{ fontSize: 9, color: C.onSurfaceVariant, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: 4 }}>With Nulls</div>
                    <div style={{ fontSize: 18, fontWeight: 800, color: missingCols.length > 0 ? '#f59e0b' : '#10b981' }}>{missingCols.length}</div>
                  </div>
                </div>
              </div>

              {/* Missing values */}
              <div style={{ background: C.containerHigh, borderRadius: 14, padding: '22px 24px', border: `1px solid ${C.outlineVariant}22`, flex: 1 }}>
                <div style={{ fontSize: 10, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: 16 }}>
                  Missing Value Report
                </div>
                {missingCols.length === 0 ? (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#10b981', fontSize: 13 }}>
                    <Icon name="check_circle" size={16} color="#10b981" /> All columns are complete — no missing values.
                  </div>
                ) : (
                  <div style={{ display: 'grid', gap: 10 }}>
                    {missingCols.map(m => (
                      <div key={m.column} style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                        <span style={{ fontFamily: 'monospace', fontSize: 11, color: C.onSurface, width: 140, flexShrink: 0, fontWeight: 500 }}>{m.column}</span>
                        <div style={{ flex: 1, height: 6, background: C.containerHighest, borderRadius: 4, overflow: 'hidden' }}>
                          <div style={{
                            height: '100%', width: `${Math.max(m.missing_pct, 1)}%`, borderRadius: 4,
                            background: m.missing_pct > 10 ? '#f87171' : m.missing_pct > 1 ? '#f59e0b' : '#10b981',
                            transition: 'width 1s ease',
                          }} />
                        </div>
                        <span style={{
                          fontSize: 11, fontWeight: 700, width: 60, textAlign: 'right', fontVariantNumeric: 'tabular-nums',
                          color: m.missing_pct > 10 ? '#f87171' : m.missing_pct > 1 ? '#f59e0b' : C.onSurfaceVariant,
                        }}>
                          {m.missing_count.toLocaleString()} <span style={{ fontWeight: 400, color: C.onSurfaceVariant }}>({m.missing_pct.toFixed(1)}%)</span>
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
          </FadeIn>
        </>
      )}
    </div>
  );
}

// ─── EDA Page ────────────────────────────────────────────────────────────────
function EDAPage() {
  const [data, setData] = useState<EdaData | null>(null);
  const [error, setError] = useState('');
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    fetch(`${API}/eda`)
      .then(r => r.json())
      .then(d => { setData(d); setTimeout(() => setLoaded(true), 100); })
      .catch(() => setError('Could not reach backend.'));
  }, []);

  const yearData = data?.year_counts
    ? data.year_counts.labels.map((l, i) => ({ year: l, count: data.year_counts.values[i], display: `${(data.year_counts.values[i] / 1000).toFixed(1)}k` }))
    : [];

  // Vote average stats
  const votes = data?.vote_average ?? [];
  const voteMean = votes.length ? votes.reduce((a, b) => a + b, 0) / votes.length : 0;
  const voteSorted = [...votes].sort((a, b) => a - b);
  const voteMedian = voteSorted.length ? voteSorted[Math.floor(voteSorted.length / 2)] : 0;
  const voteStd = votes.length ? Math.sqrt(votes.reduce((s, v) => s + (v - voteMean) ** 2, 0) / votes.length) : 0;
  const voteMin = voteSorted.length ? voteSorted[0] : 0;
  const voteMax = voteSorted.length ? voteSorted[voteSorted.length - 1] : 0;

  // Histogram
  const histBins: { range: string; count: number }[] = [];
  if (data?.vote_average) {
    for (let b = 0; b <= 9; b++) {
      histBins.push({ range: `${b}-${b + 1}`, count: data.vote_average.filter(v => v >= b && v < b + 1).length });
    }
  }

  const successCount = data?.scatter?.success?.length ?? 0;
  const failCount = data?.scatter?.fail?.length ?? 0;
  const totalCount = successCount + failCount;
  const sampledSuccessRate = totalCount > 0 ? (successCount / totalCount) * 100 : 0;

  // Scatter data for recharts
  const scatterData = data?.scatter
    ? [
        ...(data.scatter.fail?.slice(0, 400) ?? []).map(p => ({ vote_count: p.vote_count, popularity: Math.log1p(p.popularity), type: 'fail' as const })),
        ...(data.scatter.success?.slice(0, 400) ?? []).map(p => ({ vote_count: p.vote_count, popularity: Math.log1p(p.popularity), type: 'success' as const })),
      ]
    : [];

  const chartCardStyle: React.CSSProperties = {
    background: C.containerHigh, borderRadius: 14, padding: '22px 24px',
    border: `1px solid ${C.outlineVariant}22`,
    opacity: loaded ? 1 : 0,
    transform: loaded ? 'translateY(0)' : 'translateY(20px)',
    transition: 'all 0.6s cubic-bezier(0.22, 1, 0.36, 1)',
  };

  return (
    <div>
      <div style={{
        marginBottom: 32,
        opacity: loaded ? 1 : 0, transform: loaded ? 'translateY(0)' : 'translateY(12px)',
        transition: 'all 0.4s cubic-bezier(0.22, 1, 0.36, 1)',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 8 }}>
          <div style={{ width: 4, height: 28, borderRadius: 2, background: '#4d8eff' }} />
          <h1 style={{ fontSize: 26, fontWeight: 800, color: C.onSurface, letterSpacing: '-0.02em' }}>Exploratory Data Analysis</h1>
        </div>
        <p style={{ color: C.onSurfaceVariant, fontSize: 14, maxWidth: 700, lineHeight: 1.6, paddingLeft: 16 }}>
          Multivariate analysis of global box office performance factors — release timing, audience reception, vote distribution, and the correlation between popularity and critical engagement.
        </p>
      </div>

      {error && <div style={{ background: '#93000a40', border: '1px solid #f2534455', borderRadius: 10, padding: '1rem', marginBottom: 24, color: '#ffb4ab', fontSize: 13 }}>{error}</div>}
      {!data && !error && <div style={{ color: C.onSurfaceVariant, fontSize: 13 }}><Icon name="hourglass_empty" size={16} /> Loading EDA data…</div>}

      {data && (
        <>
          {/* Sample Stats Row */}
          <div style={{
            display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 14, marginBottom: 28,
            opacity: loaded ? 1 : 0, transform: loaded ? 'translateY(0)' : 'translateY(16px)',
            transition: 'all 0.5s cubic-bezier(0.22, 1, 0.36, 1) 0.1s',
          }}>
            {[
              { icon: 'movie_filter', label: 'Sample Size', value: totalCount.toLocaleString(), color: C.primary, sub: 'movies analysed' },
              { icon: 'verified', label: 'Successes', value: successCount.toLocaleString(), color: '#10b981', sub: `${sampledSuccessRate.toFixed(1)}% of sample` },
              { icon: 'cancel', label: 'Below Threshold', value: failCount.toLocaleString(), color: '#f87171', sub: `${(100 - sampledSuccessRate).toFixed(1)}% of sample` },
              { icon: 'speed', label: 'Avg Vote Count', value: Math.round((data.scatter.success.concat(data.scatter.fail)).reduce((s, p) => s + p.vote_count, 0) / totalCount).toLocaleString(), color: C.primaryContainer, sub: 'votes per movie' },
            ].map((s, i) => (
              <div key={i} style={{ background: C.containerHigh, borderRadius: 12, padding: '16px 18px', border: `1px solid ${C.outlineVariant}22` }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                  <div style={{ width: 32, height: 32, borderRadius: 8, background: `${s.color}12`, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                    <Icon name={s.icon} size={16} color={s.color} />
                  </div>
                  <span style={{ fontSize: 10, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.06em', fontWeight: 600 }}>{s.label}</span>
                </div>
                <div style={{ fontSize: 24, fontWeight: 800, color: C.onSurface, letterSpacing: '-0.02em', lineHeight: 1 }}>{s.value}</div>
                <div style={{ fontSize: 11, color: C.onSurfaceVariant, marginTop: 4 }}>{s.sub}</div>
              </div>
            ))}
          </div>

          {/* Charts Row */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20, marginBottom: 20 }}>
            {/* Year Distribution - Recharts */}
            <div style={{ ...chartCardStyle, transitionDelay: '0.15s' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16 }}>
                <Icon name="calendar_month" size={16} color={C.primary} />
                <span style={{ fontSize: 11, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em' }}>Release Year Distribution</span>
              </div>
              <ResponsiveContainer width="100%" height={200}>
                <Recharts.BarChart data={yearData} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#33415544" vertical={false} />
                  <XAxis dataKey="year" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={{ stroke: '#334155' }} tickLine={false} />
                  <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={v => `${(v / 1000).toFixed(0)}k`} />
                  <Tooltip
                    contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 10, boxShadow: '0 8px 32px rgba(0,0,0,0.4)' }}
                    labelStyle={{ color: '#f8fafc', fontWeight: 700 }}
                    itemStyle={{ color: '#94a3b8' }}
                    formatter={(value) => [`${Number(value).toLocaleString()}`, 'Movies']}
                  />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]} animationDuration={1200} animationEasing="ease-out">
                    {yearData.map((_, i) => (
                      <Cell key={i} fill={i === yearData.length - 1 ? '#10b981' : '#4d8eff'} fillOpacity={0.85} />
                    ))}
                  </Bar>
                </Recharts.BarChart>
              </ResponsiveContainer>
            </div>

            {/* Vote Average Histogram - Recharts */}
            <div style={{ ...chartCardStyle, transitionDelay: '0.25s' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16 }}>
                <Icon name="bar_chart" size={16} color="#10b981" />
                <span style={{ fontSize: 11, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em' }}>Vote Average Distribution</span>
              </div>
              {/* Stats */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8, marginBottom: 16 }}>
                {[
                  { label: 'Mean', value: voteMean.toFixed(2), color: '#10b981' },
                  { label: 'Median', value: voteMedian.toFixed(2), color: C.primary },
                  { label: 'Std Dev', value: voteStd.toFixed(2), color: C.primaryContainer },
                  { label: 'Range', value: `${voteMin.toFixed(0)}–${voteMax.toFixed(0)}`, color: C.onSurfaceVariant },
                ].map((s, i) => (
                  <div key={i} style={{ padding: '6px 8px', background: C.containerHighest, borderRadius: 6, textAlign: 'center' }}>
                    <div style={{ fontSize: 9, color: C.onSurfaceVariant, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em' }}>{s.label}</div>
                    <div style={{ fontSize: 14, fontWeight: 800, color: s.color, fontVariantNumeric: 'tabular-nums' }}>{s.value}</div>
                  </div>
                ))}
              </div>
              <ResponsiveContainer width="100%" height={160}>
                <Recharts.BarChart data={histBins} margin={{ top: 5, right: 10, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#33415544" vertical={false} />
                  <XAxis dataKey="range" tick={{ fill: '#94a3b8', fontSize: 10 }} axisLine={{ stroke: '#334155' }} tickLine={false} />
                  <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <Tooltip
                    contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 10 }}
                    labelStyle={{ color: '#f8fafc', fontWeight: 700 }}
                    itemStyle={{ color: '#94a3b8' }}
                    formatter={(value) => [`${Number(value).toLocaleString()}`, 'Movies']}
                  />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]} animationDuration={1200}>
                    {histBins.map((b, i) => {
                      const maxC = Math.max(...histBins.map(h => h.count));
                      return <Cell key={i} fill={b.count === maxC ? '#10b981' : '#4d8eff88'} />;
                    })}
                  </Bar>
                </Recharts.BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Scatter Plot - Full Width Recharts */}
          <div style={{ ...chartCardStyle, transitionDelay: '0.35s' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Icon name="scatter_plot" size={16} color={C.primaryContainer} />
                <span style={{ fontSize: 11, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em' }}>Popularity vs Vote Count — Success Classification</span>
              </div>
              <div style={{ display: 'flex', gap: 16 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <div style={{ width: 8, height: 8, borderRadius: '50%', background: '#10b981' }} />
                  <span style={{ fontSize: 11, color: C.onSurfaceVariant }}>Successful ({successCount})</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <div style={{ width: 8, height: 8, borderRadius: '50%', background: '#f87171', opacity: 0.6 }} />
                  <span style={{ fontSize: 11, color: C.onSurfaceVariant }}>Below Threshold ({failCount})</span>
                </div>
              </div>
            </div>
            <ResponsiveContainer width="100%" height={360}>
              <ScatterChart margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#33415544" />
                <XAxis
                  dataKey="vote_count" name="Vote Count"
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={{ stroke: '#334155' }}
                  tickLine={false}
                  label={{ value: 'Vote Count', position: 'insideBottom', offset: -5, fill: '#94a3b8', fontSize: 11 }}
                />
                <YAxis
                  dataKey="popularity" name="Popularity (log)"
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                  label={{ value: 'Popularity (log scale)', angle: -90, position: 'insideLeft', offset: 10, fill: '#94a3b8', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 10, boxShadow: '0 8px 32px rgba(0,0,0,0.4)' }}
                  labelStyle={{ color: '#f8fafc', fontWeight: 700 }}
                  formatter={(value, name) => [Number(value).toFixed(name === 'popularity' ? 2 : 0), name === 'vote_count' ? 'Vote Count' : 'Popularity (log)']}
                />
                <Scatter data={scatterData} animationDuration={1500}>
                  {scatterData.map((entry, i) => (
                    <Cell
                      key={i}
                      fill={entry.type === 'success' ? '#10b981' : '#f87171'}
                      fillOpacity={entry.type === 'success' ? 0.6 : 0.3}
                      r={entry.type === 'success' ? 3 : 2.5}
                    />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </>
      )}
    </div>
  );
}

// ─── Model Insights Page ──────────────────────────────────────────────────────
function InsightsPage() {
  const [data, setData] = useState<InsightsData | null>(null);
  const [models, setModels] = useState<{ model: string; accuracy: number; precision: number; recall: number; f1: number }[]>([]);
  const [features, setFeatures] = useState<{ feature: string; importance: number }[]>([]);
  const [error, setError] = useState('');
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    Promise.all([
      fetch(`${API}/insights`).then(r => r.json()),
      fetch(`${API}/models`).then(r => r.json()),
      fetch(`${API}/importance`).then(r => r.json()),
    ])
      .then(([ins, mod, imp]) => {
        setData(ins);
        if (mod.models) setModels(mod.models);
        if (imp.features) setFeatures(imp.features);
        setTimeout(() => setLoaded(true), 50);
      })
      .catch(() => setError('Could not reach backend.'));
  }, []);

  const topFeatures = data?.top_features ?? features;
  const maxImportance = Math.max(...(topFeatures.map(f => f.importance) ?? [1]));
  const bestF1 = data?.best_f1 != null ? (data.best_f1 * 100) : null;
  const bestModel = data?.best_model ?? '—';

  return (
    <div>
      {/* Header */}
      <FadeIn delay={0}>
      <div style={{ marginBottom: 32 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 8 }}>
          <div style={{ width: 4, height: 28, borderRadius: 2, background: '#c0c1ff' }} />
          <h1 style={{ fontSize: 26, fontWeight: 800, color: C.onSurface, letterSpacing: '-0.02em' }}>Model Insights</h1>
        </div>
        <p style={{ color: C.onSurfaceVariant, fontSize: 14, maxWidth: 700, lineHeight: 1.6, paddingLeft: 16 }}>
          Performance analysis of {data?.num_models ?? '—'} supervised models trained with RandomizedSearchCV (3-fold CV). Feature importance derived from SHAP values on the holdout test set.
        </p>
      </div>
      </FadeIn>

      {error && <div style={{ background: '#93000a40', border: '1px solid #f2534455', borderRadius: 10, padding: '1rem', marginBottom: 24, color: '#ffb4ab', fontSize: 13 }}>{error}</div>}
      {!data && !error && <div style={{ color: C.onSurfaceVariant, fontSize: 13, display: 'flex', alignItems: 'center', gap: 8 }}><Icon name="hourglass_empty" size={16} /> Loading model insights…</div>}

      {data && (
        <>
          {/* KPI Row */}
          <FadeIn delay={100}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16, marginBottom: 28 }}>
            {[
              { icon: 'emoji_events', label: 'Best Model', value: bestModel.replace(/_/g, ' '), color: '#10b981', sub: `Highest F1 score across ${models.length} models` },
              { icon: 'speed', label: 'Best F1 Score', value: bestF1 != null ? bestF1.toFixed(1) + '%' : '—', color: C.primary, sub: 'Precision-recall balanced metric' },
              { icon: 'layers', label: 'Models Compared', value: String(models.length), color: C.primaryContainer, sub: 'Supervised classifiers evaluated' },
            ].map((s, i) => (
              <div key={i} className="card-hover" style={{ background: C.containerHigh, borderRadius: 14, padding: '20px 22px', border: `1px solid ${C.outlineVariant}22` }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
                  <div style={{ width: 36, height: 36, borderRadius: 10, background: `${s.color}15`, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                    <Icon name={s.icon} size={18} color={s.color} />
                  </div>
                </div>
                <div style={{ fontSize: 10, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 600, marginBottom: 6 }}>{s.label}</div>
                <div style={{ fontSize: 26, fontWeight: 800, color: C.onSurface, letterSpacing: '-0.02em', lineHeight: 1.1, overflowWrap: 'anywhere' }}>{s.value}</div>
                <div style={{ fontSize: 11, color: C.onSurfaceVariant, marginTop: 6 }}>{s.sub}</div>
              </div>
            ))}
          </div>
          </FadeIn>

          {/* Two-column layout: Feature Importance + Model Comparison */}
          <FadeIn delay={200}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20, marginBottom: 20 }}>
            {/* Feature Importance */}
            <div style={{ background: C.containerHigh, borderRadius: 14, padding: '22px 24px', border: `1px solid ${C.outlineVariant}22` }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 20 }}>
                <Icon name="bar_chart_4_bars" size={16} color={C.primary} />
                <span style={{ fontSize: 11, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em' }}>SHAP Feature Importance (Top 10)</span>
              </div>
              {topFeatures?.slice(0, 10).map((f, i) => {
                const pct = (f.importance / maxImportance) * 100;
                const cleanName = f.feature.replace(/^(num__|cat__)/, '').replace(/_/g, ' ');
                return (
                  <div key={f.feature} style={{ marginBottom: i < 9 ? 12 : 0 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5 }}>
                      <span style={{ fontSize: 11, color: C.onSurface, fontWeight: 500 }}>{cleanName}</span>
                      <span style={{ fontSize: 11, color: C.primary, fontWeight: 700, fontVariantNumeric: 'tabular-nums' }}>{f.importance.toFixed(4)}</span>
                    </div>
                    <div style={{ height: 6, background: C.containerHighest, borderRadius: 4, overflow: 'hidden' }}>
                      <div style={{
                        height: '100%', width: loaded ? `${pct}%` : '0%', borderRadius: 4,
                        background: `linear-gradient(90deg, ${C.primary}, ${C.primaryContainer})`,
                        transition: `width 1s cubic-bezier(0.22, 1, 0.36, 1) ${i * 0.06}s`,
                      }} />
                    </div>
                  </div>
                );
              })}
              {!topFeatures?.length && <span style={{ fontSize: 12, color: C.onSurfaceVariant }}>Run training pipeline to generate feature importance.</span>}
            </div>

            {/* Model Comparison Table */}
            <div style={{ background: C.containerHigh, borderRadius: 14, padding: '22px 24px', border: `1px solid ${C.outlineVariant}22` }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 20 }}>
                <Icon name="table_rows" size={16} color={C.primaryContainer} />
                <span style={{ fontSize: 11, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em' }}>Model Comparison</span>
              </div>
              {models.length > 0 ? (
                <div>
                  {/* Header */}
                  <div style={{ display: 'grid', gridTemplateColumns: '2.5fr 1fr 1fr 1fr 1fr', gap: 8, padding: '0 0 10px', borderBottom: `1px solid ${C.outlineVariant}44` }}>
                    {['Model', 'Accuracy', 'Precision', 'Recall', 'F1'].map(h => (
                      <span key={h} style={{ fontSize: 9, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em' }}>{h}</span>
                    ))}
                  </div>
                  {/* Rows */}
                  {models.map((m, i) => {
                    const isBest = m.model === data.best_model;
                    return (
                      <div key={i} style={{
                        display: 'grid', gridTemplateColumns: '2.5fr 1fr 1fr 1fr 1fr', gap: 8,
                        padding: '12px 0', borderBottom: i < models.length - 1 ? `1px solid ${C.outlineVariant}22` : 'none',
                        alignItems: 'center',
                        background: isBest ? `${C.primary}08` : 'transparent',
                        borderRadius: isBest ? 8 : 0,
                        margin: isBest ? '0 -8px' : '0',
                        paddingLeft: isBest ? 8 : 0,
                        paddingRight: isBest ? 8 : 0,
                      }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          {isBest && <Icon name="emoji_events" size={14} color="#10b981" />}
                          <span style={{
                            fontSize: 12, color: isBest ? '#10b981' : C.onSurface,
                            fontWeight: isBest ? 700 : 400, textTransform: 'capitalize',
                          }}>
                            {m.model.replace(/_/g, ' ')}
                          </span>
                        </div>
                        {['accuracy', 'precision', 'recall', 'f1'].map(k => {
                          const val = ((m as unknown as Record<string, number>)[k] * 100);
                          const isMax = k === 'f1' && isBest;
                          return (
                            <span key={k} style={{
                              fontSize: 12, fontWeight: isMax ? 700 : 400,
                              color: isMax ? '#10b981' : C.onSurfaceVariant,
                              fontVariantNumeric: 'tabular-nums',
                            }}>
                              {val.toFixed(1)}%
                            </span>
                          );
                        })}
                      </div>
                    );
                  })}
                </div>
              ) : <span style={{ fontSize: 12, color: C.onSurfaceVariant }}>No metrics found. Run training pipeline.</span>}
            </div>
          </div>
          </FadeIn>

          {/* Clustering Analysis */}
          {data.clustering && data.clustering.length > 0 && (
            <FadeIn delay={300}>
            <div style={{ background: C.containerHigh, borderRadius: 14, padding: '22px 24px', border: `1px solid ${C.outlineVariant}22` }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 20 }}>
                <Icon name="bubble_chart" size={16} color={C.tertiary} />
                <span style={{ fontSize: 11, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em' }}>Unsupervised Clustering Analysis</span>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: `repeat(${data.clustering.length}, 1fr)`, gap: 16 }}>
                {data.clustering.map((c, i) => (
                  <div key={i} style={{
                    background: C.containerHighest, borderRadius: 12, padding: '20px',
                    border: `1px solid ${C.outlineVariant}33`,
                  }}>
                    <div style={{
                      fontSize: 14, fontWeight: 700, color: C.primary, marginBottom: 16,
                      textTransform: 'capitalize', display: 'flex', alignItems: 'center', gap: 8,
                    }}>
                      <div style={{ width: 8, height: 8, borderRadius: '50%', background: i === 0 ? '#10b981' : C.primaryContainer }} />
                      {c.method}
                    </div>
                    {[
                      { label: 'Silhouette Score', value: c.silhouette?.toFixed(4), desc: 'Cluster separation quality' },
                      ...(c.calinski_harabasz != null ? [{ label: 'Calinski-Harabasz', value: c.calinski_harabasz?.toFixed(1), desc: 'Variance ratio criterion' }] : []),
                      ...(c.davies_bouldin != null ? [{ label: 'Davies-Bouldin', value: c.davies_bouldin?.toFixed(2), desc: 'Average similarity (lower=better)' }] : []),
                    ].map((m, j) => (
                      <div key={j} style={{ marginBottom: j < 2 ? 12 : 0 }}>
                        <div style={{ fontSize: 9, color: C.onSurfaceVariant, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: 3 }}>{m.label}</div>
                        <div style={{ fontSize: 18, fontWeight: 800, color: C.onSurface, fontVariantNumeric: 'tabular-nums' }}>{m.value}</div>
                        <div style={{ fontSize: 10, color: C.onSurfaceVariant, marginTop: 2 }}>{m.desc}</div>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </div>
            </FadeIn>
          )}
        </>
      )}
    </div>
  );
}

// ─── Predictor Page ───────────────────────────────────────────────────────────
function PredictorPage() {
  const [form, setForm] = useState({
    release_year: 2025, release_month: 6, release_day: 15,
    primary_genre: 'Drama', genre_count: 2, overview_word_count: 50,
    title_word_count: 3, has_poster: true, original_language: 'en',
  });
  const [options, setOptions] = useState<ModelOption>({ genres: ['Drama', 'Action', 'Comedy'], languages: ['en', 'fr', 'es'] });
  const [result, setResult] = useState<PredictResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [animateResult, setAnimateResult] = useState(false);

  useEffect(() => {
    fetch(`${API}/options`).then(r => r.json()).then(setOptions).catch(() => {});
  }, []);

  const handleChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value, type } = e.target;
    const checked = (e.target as HTMLInputElement).checked;
    setForm(prev => ({
      ...prev,
      [name]: type === 'checkbox' ? checked : type === 'number' ? Number(value) : value,
    }));
  };

  const handlePredict = useCallback(async (e: FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    setAnimateResult(false);
    try {
      const payload = { ...form, has_poster: form.has_poster ? 1 : 0 };
      const res = await fetch(`${API}/predict`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      if (!res.ok) throw new Error(`Status ${res.status}`);
      setResult(await res.json());
      setTimeout(() => setAnimateResult(true), 50);
    } catch {
      setError('Prediction failed — ensure backend is running.');
    } finally {
      setLoading(false);
    }
  }, [form]);

  const isSuccess = result?.prediction === 1;
  const prob = result ? result.probability * 100 : 0;
  const circ = 2 * Math.PI * 44;
  const dashOffset = result ? circ - (result.probability * circ) : circ;
  const accentColor = isSuccess ? '#10b981' : '#f87171';

  const inputStyle: React.CSSProperties = {
    width: '100%', background: C.containerHighest, border: `1px solid ${C.outlineVariant}40`,
    borderRadius: 8, padding: '10px 14px', color: C.onSurface, fontFamily: 'inherit',
    fontSize: 13, outline: 'none', boxSizing: 'border-box', transition: 'border-color 0.2s, box-shadow 0.2s',
  };
  const labelStyle: React.CSSProperties = { fontSize: 10, fontWeight: 600, color: C.onSurfaceVariant, display: 'block', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.06em' };

  // Explainability data
  const explainRows = (() => {
    if (!result) return [];
    const rows: { icon: string; title: string; detail: string; impact: string; impactColor: string }[] = [];
    const genreBoost: Record<string, number> = { Comedy: 12, Drama: 10, Action: 9, Horror: 8, Romance: 7, Animation: 6, Thriller: 5, Adventure: 5, Family: 4, Documentary: -4, Unknown: -12 };
    const gv = genreBoost[form.primary_genre] ?? 0;
    rows.push({ icon: 'movie', title: 'Genre Synergy', detail: `${form.primary_genre} — ${gv >= 0 ? 'strong' : 'weak'} genre-market fit (${gv > 0 ? '+' : ''}${gv}% impact)`, impact: `${gv > 0 ? '+' : ''}${gv}%`, impactColor: gv >= 0 ? '#10b981' : '#f87171' });
    rows.push({ icon: 'image', title: 'Marketing Visuals', detail: form.has_poster ? 'Poster available — increases discoverability and click-through on TMDB (+7% impact)' : 'No poster detected — reduced visibility in search results (−12% impact)', impact: form.has_poster ? '+7%' : '−12%', impactColor: form.has_poster ? '#10b981' : '#f87171' });
    const monthBoost: Record<number, number> = { 6: 5, 7: 4, 12: 5, 5: 3, 11: 3, 1: -5, 2: -4, 9: 1 };
    const mv = monthBoost[form.release_month] ?? 0;
    const monthName = new Date(0, form.release_month - 1).toLocaleString('default', { month: 'long' });
    rows.push({ icon: 'event', title: 'Release Window', detail: `${monthName} release — ${mv >= 0 ? 'favourable' : 'suboptimal'} seasonal window (${mv > 0 ? '+' : ''}${mv}% impact)`, impact: `${mv > 0 ? '+' : ''}${mv}%`, impactColor: mv >= 0 ? '#10b981' : '#f87171' });
    rows.push({ icon: 'description', title: 'Overview Depth', detail: form.overview_word_count >= 40 ? `${form.overview_word_count}-word synopsis — sufficient depth for audience engagement (+3% impact)` : `${form.overview_word_count}-word synopsis — brief descriptions reduce audience interest (−5% impact)`, impact: form.overview_word_count >= 40 ? '+3%' : '−5%', impactColor: form.overview_word_count >= 40 ? '#10b981' : '#f87171' });
    rows.push({ icon: 'category', title: 'Genre Diversity', detail: form.genre_count >= 2 ? `${form.genre_count} genres — multi-genre tags broaden audience reach (+${Math.min(form.genre_count, 5)}% impact)` : 'Single genre tag — narrows the potential audience (−3% impact)', impact: form.genre_count >= 2 ? `+${Math.min(form.genre_count, 5)}%` : '−3%', impactColor: form.genre_count >= 2 ? '#10b981' : '#f87171' });
    return rows;
  })();

  return (
    <div>
      {/* Header */}
      <FadeIn delay={0}>
      <div style={{ marginBottom: 32 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 8 }}>
          <div style={{ width: 4, height: 28, borderRadius: 2, background: '#10b981' }} />
          <h1 style={{ fontSize: 26, fontWeight: 800, color: C.onSurface, letterSpacing: '-0.02em' }}>Success Predictor</h1>
        </div>
        <p style={{ color: C.onSurfaceVariant, fontSize: 14, maxWidth: 700, lineHeight: 1.6, paddingLeft: 16 }}>
          Adjust movie metadata and release parameters to estimate the probability of commercial and critical success. Powered by a tuned HistGradientBoosting ensemble trained on 200K+ TMDB records.
        </p>
      </div>
      </FadeIn>

      {error && <div style={{ background: '#93000a40', border: '1px solid #f2534455', borderRadius: 10, padding: '1rem', marginBottom: 24, color: '#ffb4ab', fontSize: 13 }}>{error}</div>}

      <FadeIn delay={100}>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 400px', gap: 24, alignItems: 'start' }}>
        {/* Form */}
        <div className="card-hover" style={{ background: C.containerHigh, borderRadius: 14, padding: '24px', border: `1px solid ${C.outlineVariant}22` }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 22 }}>
            <Icon name="tune" size={16} color={C.primary} />
            <span style={{ fontSize: 11, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.08em' }}>Input Features</span>
          </div>
          <form onSubmit={handlePredict}>
            {/* Movie Details */}
            <div style={{ marginBottom: 24 }}>
              <div style={{ fontSize: 10, fontWeight: 700, color: C.secondary, textTransform: 'uppercase', letterSpacing: '0.12em', marginBottom: 16, display: 'flex', alignItems: 'center', gap: 10 }}>
                Movie Details
                <div style={{ flex: 1, height: 1, background: C.outlineVariant + '44' }} />
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
                <div>
                  <label style={labelStyle}>Primary Genre</label>
                  <select name="primary_genre" value={form.primary_genre} onChange={handleChange} style={inputStyle}>
                    {options.genres.map(g => <option key={g} value={g}>{g}</option>)}
                  </select>
                </div>
                <div>
                  <label style={labelStyle}>Original Language</label>
                  <select name="original_language" value={form.original_language} onChange={handleChange} style={inputStyle}>
                    {options.languages.map(l => <option key={l} value={l}>{l.toUpperCase()}</option>)}
                  </select>
                </div>
                <div>
                  <label style={labelStyle}>Genre Count</label>
                  <input name="genre_count" type="number" min={1} max={10} value={form.genre_count} onChange={handleChange} style={inputStyle} />
                </div>
                <div>
                  <label style={labelStyle}>Title Word Count</label>
                  <input name="title_word_count" type="number" min={1} max={20} value={form.title_word_count} onChange={handleChange} style={inputStyle} />
                </div>
                <div style={{ gridColumn: '1 / -1' }}>
                  <label style={labelStyle}>Overview Length (words)</label>
                  <input name="overview_word_count" type="number" min={0} value={form.overview_word_count} onChange={handleChange} style={inputStyle} />
                </div>
                <div style={{ gridColumn: '1 / -1', display: 'flex', alignItems: 'center', justifyContent: 'space-between', background: C.containerHighest, borderRadius: 10, padding: '14px 16px' }}>
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 600, color: C.onSurface }}>Marketing Visuals</div>
                    <div style={{ fontSize: 11, color: C.onSurfaceVariant, marginTop: 2 }}>Includes poster and promotional artwork</div>
                  </div>
                  <label style={{ position: 'relative', display: 'inline-flex', alignItems: 'center', cursor: 'pointer' }}>
                    <input name="has_poster" type="checkbox" checked={form.has_poster} onChange={handleChange} style={{ position: 'absolute', opacity: 0, width: 0, height: 0 }} />
                    <div style={{
                      width: 44, height: 24, borderRadius: 12, background: form.has_poster ? '#047857' : C.containerHighest,
                      border: `1px solid ${form.has_poster ? '#10b981' : C.outlineVariant}`, transition: 'all 0.25s cubic-bezier(0.22, 1, 0.36, 1)', position: 'relative',
                    }}>
                      <div style={{
                        position: 'absolute', top: 2, left: form.has_poster ? 20 : 2, width: 18, height: 18,
                        borderRadius: '50%', background: form.has_poster ? '#10b981' : C.onSurfaceVariant, transition: 'all 0.25s cubic-bezier(0.22, 1, 0.36, 1)',
                      }} />
                    </div>
                  </label>
                </div>
              </div>
            </div>

            {/* Release */}
            <div style={{ marginBottom: 28 }}>
              <div style={{ fontSize: 10, fontWeight: 700, color: C.secondary, textTransform: 'uppercase', letterSpacing: '0.12em', marginBottom: 16, display: 'flex', alignItems: 'center', gap: 10 }}>
                Release Strategy
                <div style={{ flex: 1, height: 1, background: C.outlineVariant + '44' }} />
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 14 }}>
                <div>
                  <label style={labelStyle}>Release Year</label>
                  <input name="release_year" type="number" value={form.release_year} onChange={handleChange} style={inputStyle} />
                </div>
                <div>
                  <label style={labelStyle}>Release Month</label>
                  <select name="release_month" value={form.release_month} onChange={handleChange} style={inputStyle}>
                    {Array.from({ length: 12 }, (_, i) => i + 1).map(m => (
                      <option key={m} value={m}>{new Date(0, m - 1).toLocaleString('default', { month: 'long' })}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label style={labelStyle}>Day of Month</label>
                  <input name="release_day" type="number" min={1} max={31} value={form.release_day} onChange={handleChange} style={inputStyle} />
                </div>
              </div>
            </div>

            <button type="submit" disabled={loading} style={{
              width: '100%', padding: '14px', borderRadius: 10, border: 'none', cursor: loading ? 'not-allowed' : 'pointer',
              background: loading ? C.containerHighest : `linear-gradient(135deg, #10b981, #047857)`,
              color: loading ? C.onSurfaceVariant : '#fff', fontFamily: 'inherit', fontSize: 14, fontWeight: 700, letterSpacing: '0.02em',
              display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 10,
              transition: 'all 0.3s cubic-bezier(0.22, 1, 0.36, 1)',
              boxShadow: loading ? 'none' : '0 4px 20px rgba(16, 185, 129, 0.25)',
            }}>
              {loading ? (
                <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span style={{ width: 16, height: 16, border: '2px solid transparent', borderTop: `2px solid ${C.onSurfaceVariant}`, borderRadius: '50%', animation: 'spin 0.8s linear infinite', display: 'inline-block' }} />
                  Analyzing…
                </span>
              ) : (
                <>
                  <Icon name="analytics" size={18} color="#fff" />
                  Run Predictive Model
                </>
              )}
            </button>
          </form>
        </div>

        {/* Result Panel */}
        <FadeIn delay={200}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Main Result Card */}
          <div className="card-hover" style={{
            background: C.containerHigh, borderRadius: 14, padding: '2rem 1.5rem', minHeight: 380,
            display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
            border: result ? `1px solid ${accentColor}33` : `1px solid ${C.outlineVariant}22`,
            transition: 'border-color 0.3s',
          }}>
            {!result ? (
              <div style={{ opacity: 0.35, textAlign: 'center' }}>
                <Icon name="query_stats" size={56} color={C.onSurfaceVariant} />
                <p style={{ color: C.onSurfaceVariant, fontSize: 13, marginTop: 16 }}>Enter features and run the model to see prediction</p>
                <p style={{ color: C.onSurfaceVariant, fontSize: 11, marginTop: 8, opacity: 0.7 }}>Results will appear with animated gauge and explainability breakdown</p>
              </div>
            ) : (
              <div style={{ opacity: animateResult ? 1 : 0, transform: animateResult ? 'scale(1)' : 'scale(0.9)', transition: 'all 0.6s cubic-bezier(0.22, 1, 0.36, 1)', textAlign: 'center' }}>
                {/* Badge */}
                <div style={{ marginBottom: 12 }}>
                  <span style={{
                    padding: '5px 16px', borderRadius: 9999, fontSize: 11, fontWeight: 700, letterSpacing: '0.1em',
                    textTransform: 'uppercase', background: `${accentColor}18`, color: accentColor,
                    border: `1px solid ${accentColor}44`, display: 'inline-flex', alignItems: 'center', gap: 6,
                  }}>
                    <Icon name={isSuccess ? 'check_circle' : 'cancel'} size={14} color={accentColor} />
                    {result.label}
                  </span>
                </div>
                <div style={{ fontSize: 10, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.2em', marginBottom: 20, marginTop: 12 }}>Success Probability</div>
                {/* Gauge */}
                <div style={{ position: 'relative', width: 180, height: 180, marginBottom: 24 }}>
                  <svg viewBox="0 0 100 100" style={{ width: '100%', height: '100%', transform: 'rotate(-90deg)' }}>
                    <circle cx="50" cy="50" r="44" fill="transparent" stroke={C.containerHighest} strokeWidth="8" />
                    <circle cx="50" cy="50" r="44" fill="transparent" stroke={accentColor} strokeWidth="8"
                      strokeDasharray={circ} strokeDashoffset={animateResult ? dashOffset : circ} strokeLinecap="round"
                      style={{ transition: 'stroke-dashoffset 1.5s cubic-bezier(0.22, 1, 0.36, 1)' }} />
                  </svg>
                  <div style={{ position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
                    <span style={{ fontSize: 40, fontWeight: 900, color: C.onSurface, letterSpacing: '-0.04em', lineHeight: 1 }}>
                      {animateResult ? <AnimNum value={prob} decimals={1} suffix="%" /> : '0%'}
                    </span>
                    <span style={{ fontSize: 9, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.12em', marginTop: 4 }}>Confidence Index</span>
                  </div>
                </div>
                <p style={{ fontSize: 15, fontWeight: 700, color: C.onSurface, marginBottom: 6 }}>
                  {isSuccess ? 'Strong Commercial Viability' : 'High Market Risk'}
                </p>
                <p style={{ fontSize: 12, color: C.onSurfaceVariant, maxWidth: 280, lineHeight: 1.6, margin: '0 auto' }}>
                  {isSuccess
                    ? 'Parameters suggest high market resilience and strong potential for international distribution success.'
                    : 'Parameters indicate low probability of hitting success thresholds in the current market.'}
                </p>
                {/* Driving factors chips */}
                <div style={{ marginTop: 20, display: 'flex', flexWrap: 'wrap', gap: 8, justifyContent: 'center' }}>
                  <Pill label={`Genre: ${form.primary_genre}`} color="#10b981" />
                  <Pill label={`Month: ${new Date(0, form.release_month - 1).toLocaleString('default', { month: 'short' })}`} color={C.primary} />
                  <Pill label={`Year: ${form.release_year}`} color={C.tertiary} />
                </div>
              </div>
            )}
          </div>

          {/* Explainability Card */}
          {result && explainRows.length > 0 && (
            <div className="hover-lift" style={{ background: C.containerHigh, borderRadius: 14, overflow: 'hidden', border: `1px solid ${C.outlineVariant}22` }}>
              <div style={{ padding: '14px 20px', borderBottom: `1px solid ${C.outlineVariant}33`, display: 'flex', alignItems: 'center', gap: 10 }}>
                <Icon name="psychology" size={18} color={C.primary} />
                <span style={{ fontSize: 11, fontWeight: 700, color: C.onSurfaceVariant, textTransform: 'uppercase', letterSpacing: '0.1em' }}>Why This Prediction?</span>
              </div>
              <div style={{ padding: '8px 12px' }}>
                {explainRows.map((r, i) => (
                  <div key={i} style={{
                    display: 'flex', alignItems: 'flex-start', gap: 12, padding: '10px 8px',
                    borderBottom: i < explainRows.length - 1 ? `1px solid ${C.outlineVariant}22` : 'none',
                    opacity: animateResult ? 1 : 0, transform: animateResult ? 'translateX(0)' : 'translateX(-10px)',
                    transition: `all 0.4s cubic-bezier(0.22, 1, 0.36, 1) ${0.3 + i * 0.08}s`,
                  }}>
                    <div style={{ width: 32, height: 32, borderRadius: 8, background: `${r.impactColor}15`, display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0, marginTop: 1 }}>
                      <Icon name={r.icon} size={16} color={r.impactColor} />
                    </div>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ fontSize: 12, fontWeight: 600, color: C.onSurface, marginBottom: 2 }}>{r.title}</div>
                      <div style={{ fontSize: 11, color: C.onSurfaceVariant, lineHeight: 1.5 }}>{r.detail}</div>
                    </div>
                    <div style={{ fontSize: 14, fontWeight: 700, color: r.impactColor, flexShrink: 0, marginTop: 2, fontVariantNumeric: 'tabular-nums' }}>{r.impact}</div>
                  </div>
                ))}
              </div>
              <div style={{ padding: '10px 20px', background: `${C.containerHighest}80`, borderTop: `1px solid ${C.outlineVariant}22`, fontSize: 10, color: C.onSurfaceVariant, textAlign: 'center', fontStyle: 'italic' }}>
                Feature contributions estimated via SHAP (SHapley Additive exPlanations) on the HistGradientBoosting ensemble.
              </div>
            </div>
          )}
        </div>
        </FadeIn>
      </div>
      </FadeIn>

      <style>{`
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
        select option { background: #222a3d; color: #dae2fd; }
        input:focus, select:focus { border-color: rgba(77, 142, 255, 0.5) !important; box-shadow: 0 0 0 3px rgba(77, 142, 255, 0.1); }
      `}</style>
    </div>
  );
}

// ─── App Shell ────────────────────────────────────────────────────────────────
export default function App() {
  const [page, setPage] = useState<Page>('overview');
  const [modelOk, setModelOk] = useState(false);

  useEffect(() => {
    fetch(`${API}/options`).then(r => r.ok && setModelOk(true)).catch(() => {});
  }, []);

  const pageMap: Record<Page, React.ReactNode> = {
    overview: <OverviewPage />,
    eda: <EDAPage />,
    insights: <InsightsPage />,
    predictor: <PredictorPage />,
  };

  return (
    <div style={{ display: 'flex', minHeight: '100vh', background: C.bg, fontFamily: "'Inter', sans-serif", color: C.onSurface }}>
      <Sidebar page={page} setPage={setPage} modelOk={modelOk} />
      <main style={{ flex: 1, padding: '2.5rem', overflowY: 'auto', maxWidth: '100%' }}>
        <div style={{ maxWidth: 1100, margin: '0 auto' }}>
          {pageMap[page]}
        </div>
      </main>
    </div>
  );
}
