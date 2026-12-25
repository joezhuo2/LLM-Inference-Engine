export type StopBox = { top: number; bottom: number; card: number; stick?: number };
export type View = { height: number; ceiling: number; pinned: boolean };
export type Rest = { from: number; to: number };

const EDGE = 24;

export function stickTop(card: number, view: View): number {
  const room = view.height - view.ceiling;
  return card + 2 * EDGE <= room ? view.ceiling + (room - card) / 2 : view.height - card - EDGE;
}

export function restWindows(boxes: StopBox[], view: View): Rest[] {
  let last = -Infinity;
  return boxes.map((b) => {
    const room = view.height - view.ceiling;
    const stick = b.stick ?? stickTop(b.card, view);
    const from = Math.max(last + 1, view.pinned ? b.top - stick : b.top - view.ceiling - room * 0.4);
    const to = Math.max(from, view.pinned ? b.bottom - b.card - stick : b.top + b.card - view.ceiling - room * 0.62);
    last = to;
    return { from, to };
  });
}

export function stopAt(scroll: number, rests: Rest[]): number {
  if (!rests.length || scroll <= rests[0].to) return 0;
  for (let i = 1; i < rests.length; i++) {
    if (scroll < rests[i].from) return i - 1 + (scroll - rests[i - 1].to) / (rests[i].from - rests[i - 1].to);
    if (scroll <= rests[i].to) return i;
  }
  return rests.length - 1;
}

export function scrollFor(i: number, rests: Rest[]): number {
  const { from, to } = rests[i];
  return from + Math.min((to - from) / 2, 60);
}
