"""vscene.py - a zoom scene whose stops last as long as their spoken sentences."""
import kit as K
import voiced


class VZ(K.Zoom):
    """stops: [(line name(s) or None, item dict)] in side-by-side order; None = silent reference object. first = index of the stop shown during the hook."""
    def __init__(self, V, stops, T0, move=.8, first=None, tail=.25, lead=.12, **kw):
        t = T0
        self.arr = {}
        for n, it in stops:
            if n is None:
                it["stop"] = False
                continue
            e = t + it.get("lead", lead)
            for x in (n if isinstance(n, tuple) else (n,)):
                e = V.put(x, e) + .08
            it["hold"] = max(e + .02 - t - move, .8)
            t += move + it["hold"]
        super().__init__([i for _, i in stops], "", "", move=move, t0=T0, tail=tail, **kw)
        self.f = self.st[-1 if first is None else first]
        a = self.seg[0]
        self.seg[0] = a[:3] + (self.f, a[4])

    def cam(self, t):
        if t < self.t0:
            return self._c(self.f, 1.0 + .09 * t) + (None, self.f)
        return super().cam(t)

    def at(self, it, t):
        """Screen x and pixels per unit of an item."""
        cx, S = self.cam(t)[:2]
        return 540 + (it["x"] - cx) * S, S
