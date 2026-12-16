"""Проверка API и измерение задержки по HTTP на локальном компьютере."""
import json, threading, time, io, platform, subprocess, http.client
from pathlib import Path
from PIL import Image
import numpy as np
from app import server, running
from engine import BASE

def check():
    http=server(0)
    threading.Thread(target=http.serve_forever,daemon=True).start()
    def call(data=None,mime='image/jpeg',code=200,path='/api/predict',crop='',mode='standard'):
        con=http_module.HTTPConnection('127.0.0.1',http.server_port,timeout=10)
        try:
            con.request('GET' if data is None else 'POST',path,body=data,headers={'Content-Type':mime,'X-Crop':crop,'X-Mode':mode})
            r=con.getresponse()
            raw=r.read()
            assert r.status==code,(r.status,raw[:200])
            return json.loads(raw) if r.headers.get_content_type()=='application/json' else raw
        finally:
            con.close()
    try:
        assert running(http.server_port)
        cases=[]
        images=[(BASE/'examples'/f'{name}.jpg').read_bytes() for name in ['apple','potato','tomato']]
        assert 'Что с листом?' in call(path='/').decode()
        assert len(call(path='/api/classes')['classes'])==23
        for data,expected in zip(images,['Apple___Apple_scab','Potato___healthy','Tomato___Late_blight']):
            answer=call(data)['top']
            assert len(answer)==3 and answer[0]['label']==expected
            cases.append((expected,200))
        assert len(call(path='/api/classes')['reference'])==23
        assert call(path='/reference/02.jpg').startswith(b'\xff\xd8')
        rust=(BASE/'examples/rust.jpg').read_bytes()
        assert call(rust)['top'][0]['label']=='Apple___Cedar_apple_rust'
        assert all(r['crop']=='Яблоня' for r in call(rust,crop='Apple')['top'])
        wrong=call(rust,crop='Tomato')
        assert wrong['status']=='mismatch' and not wrong['top']
        assert call(rust,crop='Unknown',code=422)['error']
        for rgb in [(255,255,255),(0,128,0),(0,0,0)]:
            uniform=io.BytesIO()
            Image.new('RGB',(320,240),rgb).save(uniform,'PNG')
            answer=call(uniform.getvalue(),'image/png')
            assert answer['status']=='unfamiliar' and not answer['top']
        cases.extend([('gallery',200),('rust',200),('manual crop',200),
                      ('mismatch',200),('unknown crop',422),('uniform x3',200)])
        buf=io.BytesIO()
        Image.open(io.BytesIO(images[0])).save(buf,'PNG')
        assert call(buf.getvalue(),'image/png')['top'][0]['label']=='Apple___Apple_scab'
        cases.append(('PNG',200))
        small=io.BytesIO()
        Image.new('RGB',(16,16)).save(small,'PNG')
        for label,data,mime,code in [('empty',b'','image/jpeg',400),('type',b'text','text/plain',415),
                ('corrupt',b'bad','image/jpeg',422),('small',small.getvalue(),'image/png',422),
                ('large',b'0'*(8*1024*1024+1),'image/png',413)]:
            if code==413:
                # Объявленный размер превышает лимит. Сервер отклоняет запрос до чтения тела.
                con=http_module.HTTPConnection('127.0.0.1',http.server_port,timeout=5)
                con.request('POST','/api/predict',headers={'Content-Length':str(len(data)),'Content-Type':mime})
                response=con.getresponse()
                assert response.status==code and json.loads(response.read())['error']
                con.close()
            else:
                assert call(data,mime,code)['error']
            cases.append((label,code))
        assert call(path='/missing',code=404)['error']
        cases.append(('unknown path',404))
        for i in range(9):call(images[i%3])
        durations=[]
        for i in range(120):
            start=time.perf_counter_ns()
            call(images[i%3])
            durations.append((time.perf_counter_ns()-start)/1e6)
        result=dict(cases=cases,median_ms=float(np.median(durations)),p95_ms=float(np.percentile(durations,95)),
                    n=len(durations),python=platform.python_version(),system=platform.platform(),raw_ms=durations)
        # Те же файлы для измерения затрат второго режима, без оценки качества.
        for i in range(9):
            call(images[i%3],mode='field')
        field_times=[]
        for i in range(120):
            start=time.perf_counter_ns()
            call(images[i%3],mode='field')
            field_times.append((time.perf_counter_ns()-start)/1e6)
        result['field']=dict(n=len(field_times),median_ms=float(np.median(field_times)),
                             p95_ms=float(np.percentile(field_times,95)),raw_ms=field_times)
        if platform.system()=='Darwin':
            for key in ['machdep.cpu.brand_string','hw.memsize','hw.ncpu']:
                result[key]=subprocess.check_output(['sysctl','-n',key],text=True).strip()
            result['macOS']=platform.mac_ver()[0]
        (BASE/'results'/'api.json').write_text(json.dumps(result,indent=2))
        print({k:v for k,v in result.items() if k not in ('raw_ms','field')})
    finally:
        http.shutdown()
        http.server_close()

import http.client as http_module
if __name__=='__main__':
    check()
