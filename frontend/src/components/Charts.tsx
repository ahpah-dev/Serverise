import React from 'react';

interface Series {
  label: string;
  color: string;
  points: { x: number; y: number }[];
}

export const TelemetryLineChart: React.FC<{
  title: string;
  subtitle?: string;
  series: Series[];
  unit?: string;
  height?: number;
}> = ({ title, subtitle, series, unit = '', height = 190 }) => {
  const width = 560;
  const padL = 48;
  const padR = 16;
  const padT = 16;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allPts = series.flatMap((s) => s.points);
  const hasData = allPts.length > 0;

  let minX = 0;
  let maxX = 10;
  let minY = 0;
  let maxY = 1;

  if (hasData) {
    minX = Math.min(...allPts.map((p) => p.x));
    maxX = Math.max(...allPts.map((p) => p.x));
    if (maxX === minX) maxX = minX + 1;
    minY = Math.min(...allPts.map((p) => p.y));
    maxY = Math.max(...allPts.map((p) => p.y));
    const span = Math.max(1e-4, maxY - minY);
    minY = Math.max(0, minY - span * 0.12);
    maxY = maxY + span * 0.12;
  }

  const mapX = (x: number) => padL + ((x - minX) / (maxX - minX)) * plotW;
  const mapY = (y: number) => padT + plotH - ((y - minY) / (maxY - minY)) * plotH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + t * (maxY - minY));

  return (
    <div className="rounded-lg border border-[#1F293B] bg-[#10151E] p-4">
      <div className="mb-2 flex items-center justify-between gap-3">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#E6EDF7]">{title}</h3>
          {subtitle && <p className="text-[11px] text-[#7D8CA3]">{subtitle}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {series.map((s) => {
            const latest = s.points[s.points.length - 1];
            return (
              <div key={s.label} className="flex items-center gap-1.5 text-[11px]">
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: s.color }} />
                <span className="text-[#94A3B8]">{s.label}:</span>
                <span className="font-mono font-medium text-[#E6EDF7]">
                  {latest ? `${latest.y.toFixed(latest.y >= 100 ? 0 : 3)}${unit}` : '--'}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full overflow-visible">
        {yTicks.map((val, idx) => {
          const py = mapY(val);
          return (
            <g key={idx}>
              <line x1={padL} y1={py} x2={width - padR} y2={py} stroke="#1A2232" strokeWidth="1" />
              <text
                x={padL - 6}
                y={py + 3}
                textAnchor="end"
                className="fill-[#64748B] font-mono text-[9px]"
              >
                {val >= 100 ? val.toFixed(0) : val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {!hasData ? (
          <text
            x={width / 2}
            y={height / 2}
            textAnchor="middle"
            className="fill-[#475569] text-[11px]"
          >
            Awaiting telemetry stream...
          </text>
        ) : (
          series.map((s) => {
            if (s.points.length === 0) return null;
            const pathD = s.points
              .map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.x).toFixed(1)} ${mapY(p.y).toFixed(1)}`)
              .join(' ');
            const last = s.points[s.points.length - 1];
            return (
              <g key={s.label}>
                <path d={pathD} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" />
                <circle cx={mapX(last.x)} cy={mapY(last.y)} r="3.2" fill={s.color} />
              </g>
            );
          })
        )}

        <text x={padL} y={height - 6} className="fill-[#64748B] font-mono text-[9px]">
          step {minX}
        </text>
        <text x={width - padR} y={height - 6} textAnchor="end" className="fill-[#64748B] font-mono text-[9px]">
          step {maxX}
        </text>
      </svg>
    </div>
  );
};
