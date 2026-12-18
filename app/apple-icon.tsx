import { ImageResponse } from "next/og";

export const size = { width: 180, height: 180 };
export const contentType = "image/png";

// Same mark as app/icon.svg, on a full-bleed square (iOS rounds the corners itself).
export default function AppleIcon() {
  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", background: "#000" }}>
        <svg width="180" height="180" viewBox="0 0 32 32">
          <g stroke="#7cc4ff" strokeWidth="1.2" strokeLinecap="round" opacity="0.75">
            <line x1="15" y1="17" x2="7" y2="8.5" />
            <line x1="15" y1="17" x2="25" y2="9" />
            <line x1="15" y1="17" x2="23.5" y2="25" />
          </g>
          <circle cx="7" cy="8.5" r="2.2" fill="#7cc4ff" />
          <circle cx="25" cy="9" r="1.7" fill="#7cc4ff" />
          <circle cx="23.5" cy="25" r="1.3" fill="#7cc4ff" />
          <circle cx="8" cy="24" r="0.9" fill="#fff" opacity="0.35" />
          <circle cx="15" cy="17" r="3.3" fill="#fff" />
        </svg>
      </div>
    ),
    size,
  );
}
