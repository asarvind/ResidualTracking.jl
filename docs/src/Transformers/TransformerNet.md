# Transformers

```@raw html
<figure class="fig" id="transformer-net-forward-pass">
<div style="display:flex;justify-content:center;">
<svg width="900" height="240" viewBox="0 0 900 240" xmlns="http://www.w3.org/2000/svg">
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

  <rect x="10" y="25" width="90" height="40" class="box"/>
  <text x="55" y="50" text-anchor="middle" class="text">x</text>

  <rect x="10" y="95" width="90" height="46" class="box"/>
  <text x="55" y="118" text-anchor="middle" class="text">Relative</text>
  <text x="55" y="133" text-anchor="middle" class="text">Position</text>

  <rect x="10" y="170" width="90" height="46" class="box"/>
  <text x="55" y="193" text-anchor="middle" class="text">Absolute</text>
  <text x="55" y="208" text-anchor="middle" class="text">Position</text>

  <rect x="140" y="100" width="90" height="40" class="box"/>
  <text x="185" y="125" text-anchor="middle" class="text">Concatenate</text>

  <rect x="270" y="100" width="110" height="40" class="box"/>
  <text x="325" y="120" text-anchor="middle" class="text">Input</text>
  <text x="325" y="135" text-anchor="middle" class="text">Projection</text>

  <rect x="410" y="100" width="150" height="40" class="box"/>
  <text x="485" y="120" text-anchor="middle" class="text">Transformer</text>
  <text x="485" y="135" text-anchor="middle" class="text">Stack</text>

  <rect x="590" y="100" width="110" height="40" class="box"/>
  <text x="645" y="120" text-anchor="middle" class="text">Output</text>
  <text x="645" y="135" text-anchor="middle" class="text">Projection</text>

  <rect x="730" y="100" width="70" height="40" class="box"/>
  <text x="765" y="125" text-anchor="middle" class="text">y</text>

  <line x1="100" y1="45" x2="140" y2="120" class="line"/>
  <line x1="100" y1="118" x2="140" y2="120" class="line"/>
  <line x1="100" y1="193" x2="140" y2="120" class="line"/>
  <line x1="230" y1="120" x2="270" y2="120" class="line"/>
  <line x1="380" y1="120" x2="410" y2="120" class="line"/>
  <line x1="560" y1="120" x2="590" y2="120" class="line"/>
  <line x1="700" y1="120" x2="730" y2="120" class="line"/>
</svg>
</div>
<figcaption>TransformerNet forward pass with relative and absolute positional features.</figcaption>
</figure>
```

```@docs
ResidualTracking.Transformers.TransformerNet
```
