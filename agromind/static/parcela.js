const width = 820;
const height = 375;

function fillPath(ctx, color, draw) {
  ctx.beginPath();
  draw(ctx);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function ellipse(ctx, x, y, radiusX, radiusY, color) {
  ctx.beginPath();
  ctx.ellipse(x, y, radiusX, radiusY, 0, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
}

function cloud(ctx, x, y, scale, color) {
  ellipse(ctx, x, y, 48 * scale, 10 * scale, color);
  ellipse(ctx, x - 13 * scale, y - 7 * scale, 22 * scale, 14 * scale, color);
  ellipse(ctx, x + 13 * scale, y - 9 * scale, 25 * scale, 15 * scale, color);
}

function landscape(ctx, weather) {
  const skies = [
    ["#e3ebc5", "#f5eed0"], ["#c7d7cc", "#e3e8d2"],
    ["#b7cbc4", "#dce4d2"], ["#a1b8b6", "#cbd9cb"],
  ];
  const sky = ctx.createLinearGradient(0, 0, 0, 230);
  sky.addColorStop(0, skies[weather][0]);
  sky.addColorStop(1, skies[weather][1]);
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, width, height);
  if (weather === 0) {
    ellipse(ctx, 665, 71, 41, 41, "#eee2a6");
    ellipse(ctx, 665, 71, 29, 29, "#f4cd71");
    cloud(ctx, 230, 75, .8, "#f5eed4");
  } else {
    cloud(ctx, 198, 75, 1.18, "#e3e9db");
    cloud(ctx, 615, 53, 1.35, "#e2e7dd");
    cloud(ctx, 452, 92, .7, "#dce5d9");
  }

  fillPath(ctx, "#aaba87", (path) => {
    path.moveTo(0, 169);
    path.bezierCurveTo(130, 45, 259, 112, 401, 155);
    path.bezierCurveTo(569, 208, 697, 68, 820, 111);
    path.lineTo(820, 254);
    path.lineTo(0, 254);
  });
  fillPath(ctx, "#829c68", (path) => {
    path.moveTo(0, 185);
    path.bezierCurveTo(151, 99, 285, 191, 421, 161);
    path.bezierCurveTo(579, 126, 646, 146, 820, 183);
    path.lineTo(820, 375);
    path.lineTo(0, 375);
  });
  fillPath(ctx, "#718d5a", (path) => {
    path.moveTo(0, 216);
    path.bezierCurveTo(216, 176, 428, 178, 820, 211);
    path.lineTo(820, 375);
    path.lineTo(0, 375);
  });
}

function soilColor(humidity, lighter) {
  const wet = humidity / 100;
  const lighten = lighter ? 13 : 0;
  return `rgb(${Math.round(156 - 62 * wet + lighten)}, ${Math.round(114 - 50 * wet + lighten)}, ${Math.round(68 - 30 * wet + lighten)})`;
}

function field(ctx, humidity) {
  fillPath(ctx, "#516f48", (path) => {
    path.moveTo(172, 198);
    path.lineTo(648, 198);
    path.lineTo(804, 364);
    path.lineTo(16, 364);
  });
  for (let row = 0; row < 5; row++) {
    const top = row / 5;
    const bottom = (row + 1) / 5;
    fillPath(ctx, soilColor(humidity, row % 2 === 0), (path) => {
      path.moveTo(178 - 150 * top, 198 + 159 * top);
      path.lineTo(642 + 150 * top, 198 + 159 * top);
      path.lineTo(642 + 150 * bottom, 198 + 159 * bottom);
      path.lineTo(178 - 150 * bottom, 198 + 159 * bottom);
    });
  }
  ctx.strokeStyle = "#503d2e45";
  ctx.lineWidth = 2;
  for (let furrow = 1; furrow < 7; furrow++) {
    const ratio = furrow / 7;
    ctx.beginPath();
    ctx.moveTo(178 + ratio * 464, 198);
    ctx.lineTo(28 + ratio * 764, 357);
    ctx.stroke();
  }
}

function plant(ctx, x, y, size, health, side) {
  ellipse(ctx, x + size * .14, y + 2, 4 + size * .3, 1.8 + size * .05, "#45352265");
  if (size < 3) {
    ellipse(ctx, x, y, 3, 1.25, "#b98b58");
    return;
  }
  const strong = health >= 60;
  const leaves = strong ? ["#325e36", "#6d924b"] : ["#77653a", "#a38b49"];
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.quadraticCurveTo(x - size * .08, y - size * .58, x + side * size * .13, y - size);
  ctx.strokeStyle = leaves[0];
  ctx.lineWidth = 1 + size * .036;
  ctx.stroke();
  for (let leaf = 0; leaf < 4; leaf++) {
    const direction = leaf % 2 === 0 ? side : -side;
    const centerY = y - size * (.28 + .17 * leaf);
    const reach = size * (.48 - .061 * leaf) * direction;
    fillPath(ctx, leaves[leaf % 2], (path) => {
      path.moveTo(x, centerY);
      path.quadraticCurveTo(x + reach * .17, centerY - size * .30, x + reach, centerY - size * .25);
      path.quadraticCurveTo(x + reach * .79, centerY + size * .008, x, centerY);
    });
  }
}

export function paintParcel(canvas, season) {
  const bounds = canvas.getBoundingClientRect();
  if (!bounds.width || !bounds.height) return;
  const resolution = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(bounds.width * resolution);
  canvas.height = Math.round(bounds.height * resolution);
  const ctx = canvas.getContext("2d");
  ctx.scale(canvas.width / width, canvas.height / height);

  const last = season?.records.at(-1);
  const weather = season?.current?.weather ?? last?.weather ?? 0;
  const humidity = season?.humidity ?? 50;
  const growth = season?.metrics.growth ?? 0;
  const health = season?.metrics.health ?? 80;
  landscape(ctx, weather);
  field(ctx, humidity);
  const maturity = growth / (season?.max_growth ?? 180);
  for (let row = 0; row < 5; row++) {
    const depth = (row + .56) / 5;
    const left = 178 - 150 * depth;
    const rowWidth = width - 2 * left;
    for (let column = 0; column < 7; column++) {
      const x = left + (column + .5) / 7 * rowWidth;
      const y = 198 + 159 * depth;
      const size = maturity * (19 + 48 * depth) * (1 + .07 * ((column + row) % 3));
      plant(ctx, x, y, size, health, column % 2 === 0 ? 1 : -1);
    }
  }
  if (weather >= 2) {
    ctx.strokeStyle = weather === 3 ? "#e2edeab0" : "#eef5ea99";
    ctx.lineWidth = 1.25;
    const drops = weather === 3 ? 54 : 27;
    ctx.beginPath();
    for (let index = 0; index < drops; index++) {
      const x = 14 + (index * 137) % 790;
      const y = 17 + (index * 41) % 324;
      ctx.moveTo(x, y);
      ctx.lineTo(x - 6, y + 13);
    }
    ctx.stroke();
  }
}
