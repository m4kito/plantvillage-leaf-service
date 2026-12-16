const $ = id => document.getElementById(id);
let file, url, version=0, refs=[], fieldMode=false;
const reasons={
  field_unknown:['Не удалось определить болезнь','Снимите один поражённый лист крупнее при рассеянном свете. Если есть возможность, положите лист на ровный фон и выберите режим «Однотонный фон».'],
  unfamiliar:['Недостаточно данных','Фото сильно отличается от учебных снимков. Проверьте, что в кадре один лист. Снимите его целиком на однотонном фоне без веток и других предметов. Для снимков яблони, картофеля и томата на растении попробуйте «Фото в саду».'],
  ambiguous:['Нет однозначного ответа','Два варианта получили близкие оценки. Попробуйте снять лист при рассеянном свете, в фокусе и без бликов.'],
  mismatch:['Культура не совпала','Модель предположила другую культуру. Проверьте выбор и попробуйте другой ракурс.']
};
function clearResult(){
  version++;
  $('warning').hidden=$('declined').hidden=$('summary').hidden=true;
  $('diagnosis').textContent=$('crop').textContent='';
  $('others').replaceChildren();$('start').hidden=fieldMode;$('fieldHelp').hidden=!fieldMode;
  $('submit').disabled=false;$('submit').textContent='Проверить лист';
}
function filterCrops(){
  for(const opt of $('plant').options){
    opt.hidden=opt.disabled=fieldMode && !['','Apple','Potato','Tomato'].includes(opt.value);
  }
  if($('plant').selectedOptions[0]?.disabled)$('plant').value='';
}
function mode(garden){
  fieldMode=garden;
  $('single').setAttribute('aria-pressed',String(!garden));
  $('garden').setAttribute('aria-pressed',String(garden));
  $('gardenNotice').hidden=!garden;$('normalNotice').hidden=garden;
  $('guide').hidden=true;
  filterCrops();clearResult();
}
$('single').onclick=()=>mode(false);
$('garden').onclick=()=>mode(true);
function reset(){
  mode(false);
  if(url)URL.revokeObjectURL(url);
  file=null;url=null;$('file').value='';$('plant').value='';
  for(const id of ['preview','actions','species','guide','modes'])$(id).hidden=true;
  $('preview').removeAttribute('src');$('drop').classList.remove('loaded');
  $('prompt').hidden=false;
}
function error(text){$('warning').textContent=text;$('warning').hidden=false;}
const offline='Нет связи с «Листком» по адресу '+location.host+'. Запустите приложение по инструкции в README и откройте вкладку с адресом из терминала. Оставьте терминал открытым.';
class ConnectionError extends Error {}
async function request(path,options={},id){
  // Анализ не меняет состояние сервера. При обрыве связи повторяем один раз.
  for(let attempt=0;attempt<2;attempt++){
    if(id!==undefined && version!==id)throw new Error('Снимок изменился');
    const controller=new AbortController();
    const timeout=setTimeout(()=>controller.abort(),15000);
    try{
      const response=await fetch(path,{...options,signal:controller.signal,redirect:'error'});
      const data=await response.blob();
      return {response,data};
    }catch(err){
      if(attempt===1)throw new ConnectionError(offline);
    }finally{clearTimeout(timeout)}
    await new Promise(resolve=>setTimeout(resolve,350));
  }
}
function gallery(){
  $('tiles').replaceChildren(...refs.filter(r=>r.id===$('browse').value).map(r=>{
    const f=document.createElement('figure'),i=document.createElement('img'),t=document.createElement('figcaption');
    i.src=r.url;i.alt=r.crop+' — '+r.state;t.textContent=r.state;f.append(i,t);return f;
  }));
}
function guide(plant){
  if(!refs.length)return;
  $('browse').value=plant||refs[0].id;
  $('guide').hidden=false;gallery();
}
async function load(f){
  reset();const id=version;
  if(!f || !f.size || f.size>8*1024*1024)return error('Выберите непустой файл до 8 МБ.');
  if(!['image/jpeg','image/png'].includes(f.type))return error('Поддерживаются только файлы JPEG и PNG.');
  url=URL.createObjectURL(f);$('preview').src=url;
  try {await $('preview').decode()}catch{if(version===id)error('Не удалось открыть фото. Проверьте файл.');return}
  if(id!==version)return;
  file=f;$('prompt').hidden=true;$('preview').hidden=$('actions').hidden=$('species').hidden=$('modes').hidden=false;
  $('drop').classList.add('loaded');
}
$('submit').onclick=async()=>{
  if(!file)return;
  clearResult();
  const id=version,plant=$('plant').value;
  $('submit').disabled=true;$('submit').textContent='Проверяем…';
  try{
    const {response:r,data}=await request('/api/predict',{method:'POST',body:file,headers:{'X-Crop':plant,'X-Mode':fieldMode?'field':'standard'}},id);
    const result=JSON.parse(await data.text());
    if(version!==id)return;
    if(!r.ok){error(result.error);return}
    $('start').hidden=$('fieldHelp').hidden=true;
    if(result.status!=='ok'){
      const [reason,advice]=result.status==='conflict'
        ? ['Модели разошлись',result.versions.map(pair=>pair.join(' · ')).join(' или ')+'. Снимите один лист крупнее, чтобы уточнить результат.']
        : reasons[result.status]||reasons.unfamiliar;
      $('reason').textContent=reason;$('advice').textContent=advice;
      $('declined').hidden=false;
      if(plant)guide(plant);else $('guide').hidden=true;
    }else{
      const [main,...rest]=result.top;
      $('summary').hidden=false;
      $('heading').textContent=fieldMode?'Фото в саду · предварительная версия':'Основная версия';
      $('alternatives').hidden=!rest.length;
      $('diagnosis').textContent=main.state;
      $('crop').textContent=main.crop+' · '+result.ms.toLocaleString('ru')+' мс';
      $('alternatives').textContent=rest.length===1?'Другой вариант':'Другие варианты';
      $('others').replaceChildren(...rest.map(x=>{
        const p=document.createElement('p');p.textContent=x.crop+' · '+x.state;return p;
      }));
      guide(plant||main.label.split('___')[0]);
    }
    if(innerWidth<=800)$('start').parentElement.scrollIntoView({block:'nearest'});
  }catch(err){
    if(id===version)error(err instanceof ConnectionError?offline:'Не удалось прочитать результат проверки. Обновите страницу и повторите попытку.');
  }
  finally{if(id===version){$('submit').disabled=false;$('submit').textContent='Проверить лист'}}
};
$('plant').onchange=()=>{clearResult();$('guide').hidden=true;if($('plant').value)guide($('plant').value)};
$('browse').onchange=gallery;
$('reset').onclick=reset;
$('restart').onclick=$('choose').onclick=$('replace').onclick=()=>{$('file').value='';$('file').click()};
$('file').onchange=e=>{if(e.target.files.length)load(e.target.files[0])};
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('drag')};
$('drop').ondragleave=()=>$('drop').classList.remove('drag');
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('drag');load(e.dataTransfer.files[0])};
for(const b of document.querySelectorAll('[data-id]')){
  b.onclick=async()=>{
    reset();const id=version;
    try{
      const {response,data}=await request('/examples/'+b.dataset.id+'.jpg',{},id);
      if(version!==id)return;
      if(!response.ok)return error('Пример недоступен. Выберите другой снимок.');
      await load(data);
    }catch(err){if(version===id)error(err instanceof ConnectionError?offline:'Не удалось открыть пример.')}
  };
}
async function catalog(){
  try{
    const {response,data}=await request('/api/classes');
    if(!response.ok)throw new Error('Нет справочника');
    const {reference}=JSON.parse(await data.text());
    refs=reference;
    const groups=new Map();
    for(const {id,crop,state} of refs){
      if(!groups.has(crop)){
        $('plant').add(new Option(crop,id));$('browse').add(new Option(crop,id));
      }
      groups.set(crop,[...(groups.get(crop)||[]),state]);
    }
    filterCrops();
    $('list').replaceChildren(...Array.from(groups,([crop,states])=>{
      const p=document.createElement('p'),strong=document.createElement('strong');
      strong.textContent=crop;p.append(strong,document.createElement('br'),states.join(', '));return p
    }));
  }catch(err){error(err instanceof ConnectionError?offline:'Не удалось получить список классов. Обновите страницу.')}
}
$('catalog').onclick=()=>document.querySelector('dialog').showModal();
$('close').onclick=()=>document.querySelector('dialog').close();
catalog();
