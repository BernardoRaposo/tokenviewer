import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = {
  title: "404",
  robots: { index: false },
};

const candidates = [
  { tok: "/", p: 1 },
  { tok: "/about", p: 0 },
  { tok: "/this-page", p: 0 },
];

export default function NotFound() {
  return (
    <main className="nf">
      <div className="nf-inner">
        <Link href="/" className="brand nf-brand">
          TOKENVIEWER
        </Link>
        <div className="nf-code mono">404</div>
        <p className="nf-lead">This token isn&apos;t in the vocabulary.</p>
        <p className="dim nf-sub">
          The model has 512 tokens and none of them leads here. Its next-token distribution for this URL:
        </p>
        <ol className="bars nf-bars">
          {candidates.map((c, i) => (
            <li key={c.tok} className={c.p === 0 ? "cut" : ""}>
              <div className="nf-row">
                <span className="rank">{String(i + 1).padStart(2, "0")}</span>
                <span className="tok">{c.tok}</span>
                <span className="track">
                  <span className="fill" style={{ transform: `scaleX(${c.p})` }} />
                </span>
                <span className="pct">{(c.p * 100).toFixed(1)}%</span>
              </div>
            </li>
          ))}
        </ol>
        <Link href="/" className="nf-back mono">
          ← sample the home page
        </Link>
      </div>
    </main>
  );
}
