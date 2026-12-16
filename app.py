"""Локальный HTTP-сервис. Загруженные снимки обрабатываются в памяти."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse, errno, http.client, json, threading, time, webbrowser
from engine import BASE, MAX_BYTES
from selective import ServiceModel
from field import FieldModel
from labels import translate, CROPS

HOST = '127.0.0.1'
SERVICE_ID = 'plantvillage-listok-v2'


def running(port):
    """Проверка локального сервиса напрямую, без системного HTTP-прокси."""
    connection = http.client.HTTPConnection(HOST, port, timeout=1)
    try:
        connection.request('GET', '/api/health')
        response = connection.getresponse()
        return (response.status == 200 and
                json.loads(response.read(256)) == {'service': SERVICE_ID})
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def server(port=8765):
    model = ServiceModel()
    field = FieldModel()
    assets = {'/':('text/html; charset=utf-8',BASE/'web/index.html'),
              '/style.css':('text/css',BASE/'web/style.css'),
              '/client.js':('text/javascript; charset=utf-8',BASE/'web/client.js')}
    for path in (BASE/'examples').glob('*.jpg'):
        assets['/examples/'+path.name] = ('image/jpeg',path)
    references = []
    for i,c in enumerate(model.classes):
        url=f'/reference/{i:02d}.jpg'
        assets[url]=('image/jpeg', BASE/'reference'/f'{i:02d}.jpg')
        crop,state=translate(c)
        references.append(dict(id=c.split('___')[0],crop=crop,state=state,url=url))
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self,status,mime,body):
            self.send_response(status)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def reply(self,http_status,**data):
            self.send_bytes(http_status,'application/json; charset=utf-8',json.dumps(data,ensure_ascii=False).encode())

        def do_GET(self):
            if self.path=='/api/health':
                self.reply(200,service=SERVICE_ID)
            elif self.path=='/api/classes':
                self.reply(200,classes=[translate(c) for c in model.classes],reference=references)
            elif self.path in assets:
                mime,path=assets[self.path]
                self.send_bytes(200,mime,path.read_bytes())
            elif self.path=='/favicon.ico':
                self.send_bytes(204,'image/x-icon',b'')
            else:
                self.reply(404,error='Страница не найдена.')

        def do_POST(self):
            if self.path!='/api/predict':
                return self.reply(404,error='Неверный адрес.')
            try:
                n=int(self.headers.get('Content-Length','0'))
            except ValueError:
                n=0
            if n<=0:
                return self.reply(400,error='Файл пуст.')
            if n>MAX_BYTES:
                return self.reply(413,error='Файл больше 8 МБ.')
            if self.headers.get_content_type() not in ('image/jpeg','image/png','application/octet-stream'):
                return self.reply(415,error='Выберите фото JPEG или PNG.')
            self.connection.settimeout(15)
            try:
                raw=self.rfile.read(n)
                if len(raw)!=n:
                    raise ValueError('Файл получен не полностью.')
                start=time.perf_counter()
                crop=self.headers.get('X-Crop','')
                if crop and crop not in CROPS:
                    raise ValueError('Культура не входит в список.')
                mode=self.headers.get('X-Mode','standard')
                if mode not in ('standard','field'):
                    raise ValueError('Неизвестный режим анализа.')
                answer=(field if mode=='field' else model).analyze(raw,crop)
                elapsed=round((time.perf_counter()-start)*1000,1)
            except ValueError as err:
                return self.reply(422,error=str(err))
            except TimeoutError:
                return self.reply(408,error='Превышено время загрузки.')
            except Exception:
                return self.reply(500,error='Не удалось выполнить анализ.')
            self.reply(200,ms=elapsed,**answer)

    return ThreadingHTTPServer((HOST,port),Handler)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--open',action='store_true')
    parser.add_argument('--reuse', action='store_true',
                        help='Открыть уже запущенный Листок или выбрать свободный порт при конфликте')
    args=parser.parse_args()
    try:
        listener=server(args.port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE or not args.reuse:
            raise
        if running(args.port):
            url=f'http://{HOST}:{args.port}/'
            print(f'Листок уже работает. Откройте {url}  Оставьте первое окно терминала открытым.',flush=True)
            if args.open:
                webbrowser.open(url)
            return
        print(f'Порт {args.port} занят другой программой. Используйте адрес ниже.',flush=True)
        listener=server(0)
    with listener as http:
        url=f'http://127.0.0.1:{http.server_port}/'
        print(f'Откройте {url}   Оставьте это окно открытым. Для остановки нажмите Ctrl+C',flush=True)
        if args.open:
            threading.Timer(.5,webbrowser.open,args=[url]).start()
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__=='__main__':
    main()
