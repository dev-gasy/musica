const $ = s => document.querySelector(s)
const key = 'musica.guide.v1'
const done = new Set(JSON.parse(localStorage.getItem(key) || '[]'))
const number = i => String(i+1).padStart(2,'0')
let current
function add(parent, tag, text, attrs = {}) {
  const element = document.createElement(tag)
  Object.assign(element, {textContent:text}, attrs)
  parent.append(element)
  return element
}
function go(i) {
  location.hash = 'diapo-' + (i+1)
}
steps.forEach(([group,title],i) => {
  if (steps[i-1]?.[0] !== group) add($('nav'),'h3',group)
  const name = number(i)+'   '+title
  add($('nav'),'a',name,{href:'#diapo-'+(i+1)})
  add($('select'),'option',name)
})
$('select').onchange = e => go(e.target.selectedIndex)
$('#prev').onclick = () => go(current-1)
$('#next').onclick = () => go((current+1)%steps.length)
$('#reset').onclick = () => {
  if (!confirm('Effacer toutes les coches du guide ?')) return
  done.clear()
  localStorage.removeItem(key)
  go(0)
  render()
}
function update() {
  let count = 0
  document.querySelectorAll('nav a').forEach((a,i) => {
    const checked = steps[i][4].every((_,j) => done.has(i+'-'+j))
    a.classList.toggle('checked',checked)
    a.setAttribute('aria-current',i===current?'step':'false')
    count += steps[i][4].filter((_,j) => done.has(i+'-'+j)).length
  })
  const total = steps.reduce((n,s) => n+s[4].length,0)
  $('#count').textContent = count+' / '+total+' commandes cochées'
  Object.assign($('#progress'),{max:total,value:count})
}
function render() {
  const index = Number(location.hash.match(/^#diapo-(\d+)$/)?.[1])-1
  current = steps[index] ? index : 0
  const [group,title,question,intro,commands,expected,links=[]] = steps[current]
  $('select').selectedIndex = current
  $('#position').textContent = 'Diapo '+number(current)+' / '+steps.length+'   ·   '+group
  document.title = title+' · Musica'
  $('h1').textContent = question
  $('#intro').textContent = intro
  $('#expected').textContent = expected
  $('section').replaceChildren()
  commands.forEach(([label,cmd,note],j) => {
    const id = current+'-'+j
    const box = add($('section'),'div','')
    const row = add(box,'label','')
    const input = add(row,'input','',{type:'checkbox',checked:done.has(id)})
    row.append(label)
    input.onchange = () => {
      if (input.checked) done.add(id)
      else done.delete(id)
      localStorage.setItem(key,JSON.stringify([...done]))
      update()
    }
    if (note) add(box,'small',note)
    const terminal = add(box,'pre','')
    const code = add(terminal,'code',cmd)
    const copy = add(terminal,'button','Copier')
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(cmd)
        copy.textContent = 'Copié ✓'
      } catch {
        const range = document.createRange()
        range.selectNodeContents(code)
        const selection = window.getSelection()
        selection.removeAllRanges()
        selection.addRange(range)
        copy.textContent = '⌘/Ctrl + C'
      }
      setTimeout(() => copy.textContent='Copier',2000)
    }
  })
  $('#links').replaceChildren()
  links.forEach(([label,href]) => add($('#links'),'a',label+' ↗',{href,target:'_blank',rel:'noopener'}))
  $('#prev').disabled = !current
  $('#next').textContent = current===steps.length-1?'Revenir au début ↻':'Diapo suivante →'
  update()
  $('nav [aria-current=step]').scrollIntoView({block:'nearest'})
  window.scrollTo(0,0)
}
window.onhashchange = render
render()
