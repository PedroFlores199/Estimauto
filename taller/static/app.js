const $ = s => document.querySelector(s);
const make = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e
};
const euro = x => new Intl.NumberFormat('es-ES', {
  style: 'currency',
  currency: 'EUR'
}).format(x);
let catalog;
const titles = {
  estimate: 'Nuevo presupuesto',
  model: 'Ficha del modelo',
  drift: 'Cambio de mercado'
};
document.querySelectorAll('nav button').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.view').forEach(e => e.classList.add('hidden'));
  $('#' + b.dataset.view).classList.remove('hidden');
  document.querySelectorAll('nav button').forEach(e => e.classList.remove('active'));
  b.classList.add('active');
  $('#heading').textContent = titles[b.dataset.view]
}));

function options(id, values) {
  $('#' + id).replaceChildren(...values.map(v => {
    const o = make('option', v);
    o.value = v;
    return o
  }))
}

function models() {
  options('model-select', catalog.brands[$('#brand').value])
}
$('#brand').addEventListener('change', models);
fetch('/api/catalog').then(r => r.json()).then(d => {
  catalog = d;
  options('brand', Object.keys(d.brands));
  models();
  options('region', d.regions);
  options('repair', d.repairs);
  options('part', d.parts);
  $('#part').value = 'Sin determinar'
}).catch(() => {
  $('#error').textContent = 'No se pudo cargar el catálogo.';
  $('#error').classList.remove('hidden')
});
const names = {
  repair: 'Tipo de reparación',
  symptom: 'Síntoma',
  dtc: 'Código de avería',
  brand: 'Marca',
  model: 'Modelo',
  year: 'Año del vehículo',
  kilometers: 'Kilometraje',
  engine: 'Motorización',
  month: 'Mes',
  severity: 'Gravedad',
  part: 'Pieza afectada',
  labor_rate_eur: 'Tarifa de mano de obra',
  parts_price_index: 'Precio de las piezas'
};
$('#repair-form').addEventListener('submit', async event => {
  event.preventDefault();
  const button = $('#calculate');
  button.disabled = true;
  button.textContent = 'Calculando…';
  try {
    const body = {
      brand: $('#brand').value,
      model: $('#model-select').value,
      year: Number($('#year').value),
      kilometers: Number($('#kilometers').value),
      engine: $('#engine').value,
      repair: $('#repair').value,
      part: $('#part').value,
      severity: Number($('#severity').value),
      region: $('#region').value,
      parts_price_index: Number($('#price-index').value)
    };
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(body)
    });
    const data = await response.json();
    if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Revisa los datos del vehículo.');
    $('#error').classList.add('hidden');
    $('#empty').classList.add('hidden');
    $('#prediction').classList.remove('hidden');
    $('#cost').textContent = euro(data.cost_eur);
    $('#interval').textContent = 'Entre ' + euro(data.cost_interval.lower) + ' y ' + euro(data.cost_interval.upper);
    $('#hours').textContent = data.labor_hours.toLocaleString('es-ES') + ' h';
    $('#version').textContent = data.model_version;
    const max = Math.max(1, ...data.explanation.map(e => Math.abs(e.amount_eur)));
    $('#explanation').replaceChildren(...data.explanation.map(item => {
      const row = make('div', undefined, 'explanation-row'),
        heading = make('div', undefined, 'explanation-heading'),
        track = make('div', undefined, 'explanation-track'),
        fill = make('div', undefined, 'explanation-fill' + (item.amount_eur > 0 ? ' positive' : ''));
      heading.append(make('span', names[item.feature] || item.feature), make('strong', (item.amount_eur >= 0 ? '+' : '−') + euro(Math.abs(item.amount_eur))));
      fill.style.width = Math.max(2, Math.abs(item.amount_eur) / max * 100) + '%';
      track.append(fill);
      row.append(heading, track);
      return row
    }));
    if (data.out_of_distribution?.length) {
      $('#distribution-warning').textContent = 'Hay datos fuera del rango observado en entrenamiento. El intervalo no está calibrado para ese caso.';
      $('#distribution-warning').classList.remove('hidden')
    } else $('#distribution-warning').classList.add('hidden')
  } catch (error) {
    $('#error').textContent = error.message;
    $('#error').classList.remove('hidden')
  } finally {
    button.disabled = false;
    button.textContent = 'Estimar reparación'
  }
});

function stat(label, value) {
  const row = make('div', undefined, 'model-stat');
  row.append(make('span', label), make('strong', value));
  return row
}
const modelNames = {
  random_forest: 'Random Forest',
  xgboost: 'XGBoost',
  lightgbm: 'LightGBM',
  median: 'Mediana global',
  group_median: 'Mediana por reparación, marca, pieza y gravedad',
  ridge: 'Ridge'
};
fetch('/api/model').then(r => {
  if (!r.ok) throw Error();
  return r.json()
}).then(d => {
  $('#connection').textContent = 'Modelo disponible';
  $('#model-card').replaceChildren(stat('Modelo', d.model), stat('Órdenes de entrenamiento', d.train_rows.toLocaleString('es-ES')), stat('Error medio en prueba', euro(d.test_metrics.cost_mae)), stat('Cobertura observada del intervalo', (d.test_coverage.cost * 100).toFixed(1) + ' %'), stat('Datos de origen', 'Sintéticos; generador reproducible'));
  $('#candidate-table').replaceChildren(...[...d.candidates, ...(d.references || [])].map(item => {
    const tr = make('tr');
    const label = (modelNames[item.name] || item.name) + (item.role === 'reference' ? ' (referencia)' : '');
    tr.append(make('td', label), make('td', euro(item.cost_mae)), make('td', item.hours_mae.toFixed(2) + ' h'));
    return tr
  }))
}).catch(() => {
  $('#connection').textContent = 'Modelo no disponible'
});
fetch('/api/reports/market').then(r => r.ok ? r.json() : null).then(d => {
  if (!d) {
    $('#market-report').textContent = 'No se ha ejecutado el experimento en este entorno.';
    return
  }
  const cards = make('div', undefined, 'market-cards');
  for (const [label, value] of [
      ['Error antes del ajuste', euro(d.before.current_market_cost_mae)],
      ['Error después', euro(d.after.current_market_cost_mae)],
      ['Mejora', d.improvement_pct.toFixed(1) + ' %']
    ]) {
    const card = make('article');
    card.append(make('span', label), make('strong', value));
    cards.append(card)
  }
  $('#market-report').append(cards, make('p', d.promoted ? 'El candidato superó la validación fija y pasó a producción.' : 'El candidato no superó el control de promoción.'), make('p', 'Medición sobre ' + d.evaluation_rows + ' órdenes sintéticas independientes, no utilizadas para reentrenar.', 'muted'))
});
