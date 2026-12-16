"""Поддерживаемые пары культура/состояние из color."""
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
