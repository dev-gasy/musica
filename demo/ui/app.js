const $ = selector => document.querySelector(selector)
const pair = $('#pair'), back = $('#back'), next = $('#next'), statusLine = $('#status')
const sets = [['G_maj','G_min'], ['E_maj','E_dim']]
const names = {G_maj:'Sol majeur', G_min:'Sol mineur', E_maj:'Mi majeur', E_dim:'Mi diminué'}
let step = 0, results = []

function track(i) {
  const id = sets[pair.selectedIndex][i]
  const card = document.createElement('article')
  card.innerHTML = `<div><b>EXTRAIT ${i ? 'B' : 'A'}</b><small>WAV</small></div>
    <canvas width="1200" height="180" aria-hidden="true"></canvas>
    <audio controls src="/examples/${id}.wav"></audio>`
  const audio = card.querySelector('audio')
  audio.onplay = () => document.querySelectorAll('audio').forEach(a => {
    if (a !== audio) a.pause()
  })
  audio.onerror = () => { statusLine.textContent = 'Lecture impossible. Vérifiez le fichier WAV.' }
  drawWave(card.querySelector('canvas'), audio).catch(() => card.querySelector('canvas').hidden = true)
  $('#tracks').append(card)
  if (results[i]) reveal(card, i)
}

async function drawWave(canvas, audio) {
  const bytes = await (await fetch(audio.src)).arrayBuffer()
  const buffer = await new OfflineAudioContext(1, 1, 22050).decodeAudioData(bytes)
  const samples = buffer.getChannelData(0)
  const ctx = canvas.getContext('2d')
  const peaks = Array.from({length:150}, (_, i) => {
    let peak = 0
    for (let j = Math.floor(i*samples.length/150); j < (i+1)*samples.length/150; j++)
      peak = Math.max(peak, Math.abs(samples[j]))
    return peak
  })
  const max = Math.max(...peaks, 0.001)
  audio.ontimeupdate = () => {
    peaks.forEach((peak, i) => {
      const h = 3 + 85 * Math.sqrt(peak/max)
      ctx.fillStyle = i < 150*audio.currentTime/audio.duration ? '#bafa98' : '#b7adff'
      ctx.fillRect(i*8, 90-h, 5, 2*h)
    })
  }
  audio.ontimeupdate()
}

function reveal(card, i) {
  const {prediction, confidence} = results[i]
  const result = document.createElement('div')
  const label = document.createElement('strong')
  label.textContent = names[prediction] || prediction.replace('_',' ')
  const score = confidence > .999 ? '> 99,9' : (confidence*100).toLocaleString('fr',{maximumFractionDigits:1})
  result.append(label, 'Confiance du modèle  ' + score + ' %')
  card.append(result)
  if (step === 2) {
    const ref = document.createElement('small')
    ref.textContent = 'Référence · ' + names[sets[pair.selectedIndex][i]]
    card.append(ref)
  }
}

function controls() {
  back.disabled = step === 0
  next.textContent = step === 2 ? 'Recommencer ↻' : !results[step] ? 'Identifier l’accord →' :
    step === 0 ? 'Passer à l’extrait B →' : 'Comparer les accords →'
}

function render() {
  document.querySelectorAll('audio').forEach(a => a.pause())
  $('#tracks').replaceChildren()
  statusLine.textContent = ''
  document.querySelectorAll('li').forEach((li,i) => {
    li.setAttribute('aria-current', i === step ? 'step' : 'false')
    li.classList.toggle('active', i <= step)
  })
  $('h1').textContent = ['Quel accord entendez-vous ?', 'Qu’est-ce qui change ?', 'Les deux accords'][step]
  $('#intro').textContent = [
    'Écoutez le premier extrait, puis demandez à Musica d’identifier l’accord.',
    'La note de départ reste la même. Écoutez la couleur du deuxième accord.',
    pair.selectedIndex ? 'De Mi majeur à Mi diminué, la tierce et la quinte descendent chacune d’un demi-ton.' :
      'De Sol majeur à Sol mineur, une seule note change. Le si devient si bémol.'
  ][step]
  if (step === 2) {
    track(0)
    track(1)
    statusLine.textContent = 'Les deux fichiers ont été envoyés sous le même nom, extrait.wav.'
  } else track(step)
  controls()
}

function reset() {
  step = 0
  results = []
  render()
}
pair.onchange = reset
back.onclick = () => { step--; render() }
next.onclick = async () => {
  if (step === 2) return reset()
  if (results[step]) { step++; return render() }
  pair.disabled = back.disabled = next.disabled = true
  statusLine.textContent = 'Analyse du signal audio…'
  try {
    const wav = await fetch($('audio').src)
    if (!wav.ok) throw Error()
    const body = new FormData()
    body.append('file', new Blob([await wav.blob()], {type:'audio/wav'}), 'extrait.wav')
    const response = await fetch('/predict', {method:'POST', body, signal:AbortSignal.timeout(60000)})
    if (!response.ok) throw Error()
    results[step] = await response.json()
    reveal($('article'), step)
    statusLine.textContent = 'Accord prédit · ' + (names[results[step].prediction] || results[step].prediction)
  } catch {
    statusLine.textContent = 'Analyse impossible. Vérifiez le serveur et le modèle, puis réessayez.'
  } finally {
    pair.disabled = next.disabled = false
    controls()
  }
}
render()
