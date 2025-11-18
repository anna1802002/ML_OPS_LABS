import os
from flask import Flask, request, jsonify
from predict import predict_iris, predict_batch

app = Flask(__name__)

@app.get('/')
def health():
    return jsonify(status='ok'), 200

@app.post('/predict')
def predict_one():
    data = request.get_json(force=True)
    pred = predict_iris(
        float(data['sepal_length']),
        float(data['sepal_width']),
        float(data['petal_length']),
        float(data['petal_width']),
    )
    return jsonify({'prediction': pred})

@app.post('/predict/batch')
def predict_many():
    """
    Body:
    { "rows": [[5.1,3.5,1.4,0.2], [6.2,3.4,5.4,2.3], ...] }
    """
    payload = request.get_json(force=True)
    preds = predict_batch(payload['rows'])
    return jsonify({'predictions': preds})

if __name__ == '__main__':
    
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=True)
