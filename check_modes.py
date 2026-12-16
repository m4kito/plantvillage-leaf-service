"""Проверки переключения режимов через локальный HTTP-сервис."""
from http.client import HTTPConnection
import json
import threading
from app import server, running
from engine import BASE
from train_field import files, FOLDER


def check():
    files('previous')
    rust = (FOLDER/'03.jpg').read_bytes()
    with server(0) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()

        def call(data, mode='field', crop='', code=200):
            con = HTTPConnection('127.0.0.1', http.server_port, timeout=15)
            try:
                con.request('POST','/api/predict',body=data,headers={
                    'Content-Type':'application/octet-stream','X-Mode':mode,'X-Crop':crop})
                response = con.getresponse()
                body = json.loads(response.read())
                assert response.status == code, (response.status,body)
                return body
            finally:
                con.close()

        try:
            assert running(http.server_port)
            assert call(rust,crop='Apple')['top'][0]['label'] == 'Apple___Cedar_apple_rust'
            disputed = call((FOLDER/'fresh11.jpg').read_bytes())
            assert disputed['status']=='conflict' and not disputed['top'] and len(disputed['versions'])==2
            assert call(rust,crop='Tomato')['status'] == 'mismatch'
            assert call(rust,mode='bad',code=422)['error']
            assert call(rust,crop='Peach',code=422)['error']
            assert call(b'broken',code=422)['error']
            assert len(call((BASE/'examples/apple.jpg').read_bytes(),mode='standard')['top']) == 3
            assert running(http.server_port)
            print('Два режима и обработка ошибок проверены.')
        finally:
            http.shutdown()


if __name__ == '__main__':
    check()
