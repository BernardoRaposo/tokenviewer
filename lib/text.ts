/** Make whitespace inside a token visible: spaces → ·, newlines → ↵, tabs → →. */
export function show(token: string): string {
  return token.replace(/ /g, "·").replace(/\r?\n/g, "↵").replace(/\t/g, "→").replace(/�/g, "◆");
}
