import requests

BASE = 'http://127.0.0.1:5000'

def test_single():
    data = {
        'sepal_length': 5.1,
        'sepal_width': 3.5,
        'petal_length': 1.4,
        'petal_width': 0.2
    }
    r = requests.post(f'{BASE}/predict', json=data)
    print('status:', r.status_code, 'body:', r.text)

def test_batch():
    rows = {
        "rows": [
            [5.1, 3.5, 1.4, 0.2],
            [6.2, 3.4, 5.4, 2.3]
        ]
    }
    r = requests.post(f'{BASE}/predict/batch', json=rows)
    print('status:', r.status_code, 'body:', r.text)

if __name__ == '__main__':
    test_single()
    test_batch()
