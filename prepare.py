"""Проверка цветной части PlantVillage и разбиение по физическим листьям."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, hashlib, io, json, random, zipfile
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps, ImageStat
import requests

CROPS = {'Apple':'Яблоня', 'Cherry_(including_sour)':'Вишня',
         'Peach':'Персик', 'Pepper,_bell':'Сладкий перец',
         'Potato':'Картофель', 'Strawberry':'Земляника', 'Tomato':'Томат'}
STATES = {
    'healthy': 'Здоровый лист',
    'Apple_scab': 'Парша', 'Black_rot': 'Чёрная гниль',
    'Cedar_apple_rust': 'Ржавчина', 'Powdery_mildew': 'Мучнистая роса',
    'Bacterial_spot': 'Бактериальная пятнистость',
    'Early_blight': 'Альтернариоз', 'Late_blight': 'Фитофтороз',
    'Leaf_scorch': 'Ожог листьев', 'Leaf_Mold': 'Листовая плесень',
    'Septoria_leaf_spot': 'Септориоз',
    'Spider_mites Two-spotted_spider_mite': 'Паутинный клещ',
    'Tomato_Yellow_Leaf_Curl_Virus': 'Жёлтая курчавость листьев'
}

def translate(label):
    crop, state = label.split('___')
    return CROPS[crop], STATES[state]

def title(label):
    return ' · '.join(translate(label))


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'
ZIP = DATA / 'plantvillage.zip'
MAP_FILE = DATA / 'leaf-map.json'
MAP_URL = 'https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/leaf-map.json'
MAP_SHA256 = '3b4b253683c6911744959a3870a92509b1faa1ee34e9f8585e21d0fe6337a25b'
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)
SEED = 42

@lru_cache(maxsize=1)
def leaf_map():
    """Проверяем версию карты, чтобы разбиение можно было повторить."""
    if MAP_FILE.is_file():
        raw = MAP_FILE.read_bytes()
    else:
        response = requests.get(MAP_URL, timeout=60)
        response.raise_for_status()
        raw = response.content
    if hashlib.sha256(raw).hexdigest() != MAP_SHA256:
        raise ValueError('Карта листьев отличается от версии исследования. Проверьте leaf-map.json.')
    if not MAP_FILE.exists():
        MAP_FILE.write_bytes(raw)
    return json.loads(raw)


def decode(data):
    with Image.open(io.BytesIO(data)) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        return rgb.resize((224, 224), Image.Resampling.BILINEAR)


def tensor(image):
    rgb = np.asarray(image, dtype=np.float32) / 255
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


def write_csv(path, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def read_csv(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))

def group_for(path, label):
    key = Path(path).stem.split('___')[-1].strip().lower()
    # Для чёрной гнили яблони в карте использовано название симптома.
    ref = 'Apple_Frogeye Spot' if label == 'Apple___Black_rot' else label
    ids = {x for x in leaf_map().get(key, []) if x.split(':::')[0] == ref}
    return next(iter(ids)) if len(ids) == 1 else ''

def assign(rows):
    by_class = defaultdict(set)
    for r in rows:
        by_class[r['label']].add(r['leaf'])
    rng = random.Random(SEED)
    parts = {}
    for c, ids in sorted(by_class.items()):
        group = sorted(ids)
        rng.shuffle(group)
        k = round(0.15 * len(group))
        assert k > 0
        for i, leaf in enumerate(group):
            parts[leaf] = 'test' if i < k else ('val' if i < 2*k else 'train')
    for r in rows:
        r['split'] = parts[r['leaf']]
    return rows

def audit(z, paths):
    for p in paths:
        c = p.split('/')[-2]
        leaf = group_for(p, c)
        crop, _, state = c.partition('___')
        reason = ('label' if not crop or not state else 'crop' if crop not in CROPS
                  else 'no_id' if not leaf else 'class' if state not in STATES else 'ok')
        r = dict(path=p, label=c, leaf=leaf, status=reason, width='', height='',
                 mode='', format='', sha256='', light='', contrast='')
        try:
            with Image.open(io.BytesIO(z.read(p))) as im:
                rgb = im.convert('RGB')
                stat = ImageStat.Stat(rgb.convert('L'))
                r.update(width=im.width, height=im.height, mode=im.mode, format=im.format,
                         sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                         light=round(stat.mean[0],2), contrast=round(stat.stddev[0],2))
                if stat.stddev[0] < 1:
                    r['status'] = 'flat'
        except (OSError, ValueError, zipfile.BadZipFile):
            r['status'] = 'broken'
        yield r

def inventory(archive=ZIP):
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not Path(archive).is_file():
        raise FileNotFoundError('Сохраните архив с Kaggle как data/plantvillage.zip, см. README.md')
    with zipfile.ZipFile(archive) as z:
        paths = sorted(p for p in z.namelist() if '/color/' in p and not p.endswith('/'))
    assert paths, 'Нужен архив Kaggle с каталогом color'
    if len(paths) < 54305:
        # Поддержка локального архива отобранных файлов с полной описью.
        if not (DATA/'inventory.csv').is_file():
            raise ValueError('Нужен полный ZIP с Kaggle или подвыборка с исходной описью.')
        rows = read_csv(DATA/'inventory.csv')
        assert paths == [r['path'] for r in rows if r['status']=='ok']
    else:
        rows = []
        for p in paths:
            label = p.split('/')[-2]
            crop, _, state = label.partition('___')
            leaf = group_for(p, label)
            status = ('label' if not crop or not state else 'crop' if crop not in CROPS
                      else 'no_id' if not leaf else 'class' if state not in STATES else 'ok')
            rows.append(dict(path=p, label=label, leaf=leaf, status=status))
        write_csv(DATA/'inventory.csv',rows)
    return rows

def prepare(archive=ZIP, catalog=None):
    rows = inventory(archive) if catalog is None else catalog
    with zipfile.ZipFile(archive) as z:
        items = list(audit(z, [r['path'] for r in rows if r['status']=='ok']))
    hashes = Counter(r['sha256'] for r in items if r['sha256'])
    for r in items:
        if hashes[r['sha256']] > 1 and r['status']=='ok':
            r['status']='duplicate'
    clean = assign([r.copy() for r in items if r['status']=='ok'])
    assert len({r['sha256'] for r in clean}) == len(clean)
    for field in ('path','leaf','sha256'):
        sets = [{r[field] for r in clean if r['split']==p} for p in ('train','val','test')]
        assert sum(map(len,sets)) == len(set.union(*sets))
    report = dict(total=len(items), classes=len(set(r['label'] for r in items)),
                  status=Counter(r['status'] for r in items), duplicate_groups=sum(n>1 for n in hashes.values()),
                  duplicate_files=sum(n for n in hashes.values() if n>1),
                  formats=Counter(f"{r['format']} {r['mode']} {r['width']}x{r['height']}" for r in items),
                  used=len(clean), groups=len({r['leaf'] for r in clean}),
                  splits=Counter(r['split'] for r in clean),
                  group_counts={p:len({r['leaf'] for r in clean if r['split']==p}) for p in ('train','val','test')})
    write_csv(DATA/'audit.csv',items)
    write_csv(DATA/'split.csv',clean)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2))
    print(report)
    return clean

def visual_data():
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(OUT / (name+'.png'), dpi=120, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    def photo(z, r):
        with Image.open(io.BytesIO(z.read(r['path']))) as image:
            return image.convert('RGB')

    GREEN = '#196653'
    rows=[r for r in read_csv(DATA/'split.csv') if r['split']=='train']
    counts=Counter(r['label'] for r in rows)
    keys=sorted(counts,key=counts.get)
    f,ax=plt.subplots(figsize=(11,7))
    ax.barh(range(len(keys)),[counts[k] for k in keys],color=GREEN,height=.73)
    ax.set_yticks(range(len(keys)),[title(k) for k in keys])
    ax.set_xlim(0,max(counts.values())*1.12)
    for i,k in enumerate(keys):ax.text(counts[k]+16,i,str(counts[k]),va='center')
    ax.set_xlabel('Число снимков в обучающей выборке')
    save(f,'balance')
    f,ax=plt.subplots(figsize=(8,2.7))
    ax.hist([float(r['light']) for r in rows],bins=35,color=GREEN,edgecolor='white')
    ax.set_xlabel('Средняя яркость снимка, шкала от 0 до 255')
    ax.set_ylabel('Снимки')
    save(f,'brightness')
    with zipfile.ZipFile(ZIP) as z:
        f,axes=plt.subplots(2,3,figsize=(9,6.2))
        for ax,c in zip(axes.flat,['Apple___healthy','Apple___Apple_scab','Apple___Cedar_apple_rust',
                                 'Potato___healthy','Potato___Early_blight','Potato___Late_blight']):
            r=next(r for r in rows if r['label']==c)
            ax.imshow(photo(z,r));ax.axis('off');ax.set_title(title(c),fontsize=12)
        save(f,'gallery')
        f,axes=plt.subplots(1,2,figsize=(6,3))
        axes[0].imshow(photo(z,rows[0]));axes[1].imshow(decode(z.read(rows[0]['path'])))
        for ax,n in zip(axes,(256,224)):
            ax.axis('off');ax.set_title(f'RGB, {n} × {n}')
        save(f,'preprocessing')


if __name__ == '__main__':
    prepare()
    visual_data()
