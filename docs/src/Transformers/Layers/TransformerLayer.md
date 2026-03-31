# Layers

```@raw html
<figure class="fig" id="transformer-layer-forward-pass">
<div style="display:flex;justify-content:center;">
<svg width="900" height="200" viewBox="0 0 900 200" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arrow" markerWidth="10" markerHeight="7" refX="10" refY="3.5" orient="auto">
      <polygon points="0 0, 10 3.5, 0 7" fill="currentColor"/>
    </marker>
    <style>
      .box { fill: none; stroke: currentColor; stroke-width: 1.6; }
      .text { font-family: sans-serif; font-size: 14px; fill: currentColor; }
      .line { stroke: currentColor; stroke-width: 1.6; marker-end: url(#arrow); }
    </style>
  </defs>

  <rect x="10" y="80" width="60" height="40" class="box"/>
  <text x="40" y="105" text-anchor="middle" class="text">x</text>

  <rect x="100" y="80" width="90" height="40" class="box"/>
  <text x="145" y="105" text-anchor="middle" class="text">LayerNorm</text>

  <rect x="220" y="80" width="90" height="40" class="box"/>
  <text x="265" y="105" text-anchor="middle" class="text">MHA</text>

  <rect x="340" y="80" width="60" height="40" class="box"/>
  <text x="370" y="105" text-anchor="middle" class="text">+</text>

  <rect x="430" y="80" width="90" height="40" class="box"/>
  <text x="475" y="105" text-anchor="middle" class="text">LayerNorm</text>

  <rect x="550" y="80" width="70" height="40" class="box"/>
  <text x="585" y="105" text-anchor="middle" class="text">FFN</text>

  <rect x="650" y="80" width="60" height="40" class="box"/>
  <text x="680" y="105" text-anchor="middle" class="text">+</text>

  <rect x="740" y="80" width="60" height="40" class="box"/>
  <text x="770" y="105" text-anchor="middle" class="text">y</text>

  <line x1="70" y1="100" x2="100" y2="100" class="line"/>
  <line x1="190" y1="100" x2="220" y2="100" class="line"/>
  <line x1="310" y1="100" x2="340" y2="100" class="line"/>
  <line x1="400" y1="100" x2="430" y2="100" class="line"/>
  <line x1="520" y1="100" x2="550" y2="100" class="line"/>
  <line x1="620" y1="100" x2="650" y2="100" class="line"/>
  <line x1="710" y1="100" x2="740" y2="100" class="line"/>

  <line x1="40" y1="80" x2="40" y2="40" class="line"/>
  <line x1="40" y1="40" x2="370" y2="40" class="line"/>
  <line x1="370" y1="40" x2="370" y2="80" class="line"/>

  <line x1="370" y1="120" x2="370" y2="160" class="line"/>
  <line x1="370" y1="160" x2="680" y2="160" class="line"/>
  <line x1="680" y1="160" x2="680" y2="120" class="line"/>
</svg>
</div>
<figcaption>Transformer layer forward pass.</figcaption>
</figure>
```

```@docs
ResidualTracking.Transformers.Layers.TransformerLayer
```
