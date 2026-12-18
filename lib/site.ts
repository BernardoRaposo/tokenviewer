// Canonical URL. Set NEXT_PUBLIC_SITE_URL for a custom domain; on Vercel the production
// domain is picked up automatically from VERCEL_PROJECT_PRODUCTION_URL.
export const SITE_URL =
  process.env.NEXT_PUBLIC_SITE_URL ??
  (process.env.VERCEL_PROJECT_PRODUCTION_URL
    ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}`
    : "http://localhost:3000");

export const SITE = {
  name: "TokenViewer",
  title: "TokenViewer — watch a tiny GPT think",
  description:
    "A 936K-parameter GPT trained from scratch on The Lord of the Rings, running token by token in your browser. Live attention, neurons and next-token probabilities.",
  author: { name: "Bernardo Raposo", url: "https://bernardoraposo.online" },
};
