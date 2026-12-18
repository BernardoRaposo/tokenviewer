import { renderOg } from "@/lib/og";

export const alt = "TokenViewer: a cloud of 512 token vectors from a tiny GPT, with its next-token candidates highlighted";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default function Image() {
  return renderOg();
}
