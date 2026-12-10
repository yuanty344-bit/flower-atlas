"""花卉识别与资料查询；上传图片仅用于当次推理，不持久化。"""
import io
import json
import secrets
import pickle
from flask import Flask, jsonify, render_template, request, send_from_directory, session
from PIL import Image, ImageOps, UnidentifiedImageError
from flowers import ROOT, FLOWERS, BY_ID, public_flowers, CHECKPOINT

def create_app(predictor=None):
    app = Flask(__name__)
    # 单进程本地服务：重启后会话失效，刷新页面即可重新获取令牌。
    app.config.update(SECRET_KEY=secrets.token_hex(32), MAX_CONTENT_LENGTH=8 * 1024 * 1024,
                      SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Strict')

    model_holder = {}
    def load_model():
        if 'model' not in model_holder:
            import torch
            from torch import nn
            from backbones import build_backbone, inference_transform
            checkpoint = CHECKPOINT
            if not checkpoint.exists():
                raise FileNotFoundError('See README.md for the required model checkpoint.')
            torch.set_num_threads(4)
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if state['flowers'] != FLOWERS:
                raise ValueError('模型与当前花卉类别不一致，请重新训练。')
            model, dimension = build_backbone(state.get('architecture', 'resnet18'))
            model.load_state_dict(state['backbone'])
            model.eval()
            head = nn.Linear(dimension, len(FLOWERS))
            head.load_state_dict(state['head'])
            head.eval()
            model_holder.update(model=model, head=head, mean=state['mean'], std=state['std'],
                                transform=inference_transform(state), architecture=state.get('architecture', 'resnet18'))
    def predict(image):
        if predictor is not None:
            return predictor(image)
        if startup_error:
            raise ValueError(startup_error)
        import torch
        with torch.inference_mode():
            x = model_holder['transform'](image).unsqueeze(0)
            features = model_holder['model'](x)
            logits = model_holder['head']((features - model_holder['mean']) / model_holder['std'])
            probabilities, labels = logits.softmax(1).sort(dim=1, descending=True)
        return [dict(flower_id=FLOWERS[int(i)]['id'], score=float(p)) for p, i in zip(probabilities[0], labels[0])]

    startup_error = None
    if predictor is None:
        try:
            load_model()
            # 启动时走一次完整推理，检查权重、预处理和输出，并预热 CPU。
            warmup = predict(Image.new('RGB', (224, 224)))
            if len(warmup) != len(FLOWERS) or not all(0 <= p['score'] <= 1 for p in warmup):
                raise ValueError('模型输出无效。')
        except (OSError, ValueError, RuntimeError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            app.logger.exception('模型启动检查失败')
            startup_error = '模型加载失败，请检查模型文件后重新启动网站。'
            model_holder.clear()

    @app.before_request
    def check_csrf():
        if request.endpoint == 'infer' and request.method == 'POST':
            expected = session.get('csrf')
            if not expected or not secrets.compare_digest(expected, request.headers.get('X-CSRF-Token', '')):
                return jsonify(error='页面已过期，请刷新后再试。'), 403

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error='图片太大，请上传小于 8MB 的图片。'), 413

    @app.get('/')
    def index():
        session.setdefault('csrf', secrets.token_hex(24))
        return render_template('index.html', csrf=session['csrf'], class_count=len(FLOWERS))

    @app.get('/api/status')
    def status():
        return jsonify(model_ready=startup_error is None, classes=len(FLOWERS), error=startup_error)

    @app.get('/api/flowers')
    def flowers():
        profiles = public_flowers()
        if not (ROOT / 'data' / 'samples.json').is_file():
            for profile in profiles:
                profile['image'] = None
        return jsonify(profiles)

    @app.get('/sample/<int:flower_id>')
    def sample(flower_id):
        path = ROOT / 'data' / 'samples.json'
        if flower_id not in BY_ID or not path.exists():
            return '', 404
        filename = json.loads(path.read_text(encoding='utf-8')).get(str(flower_id))
        if not filename:
            return '', 404
        return send_from_directory(ROOT / 'data' / 'flowers-102' / 'jpg', filename)

    @app.post('/api/predict')
    def infer():
        if 'image' not in request.files:
            return jsonify(error='请选择一张图片。'), 400
        try:
            content = request.files['image'].read()
            with Image.open(io.BytesIO(content)) as source:
                if source.width * source.height > 24_000_000 or min(source.size) < 32:
                    return jsonify(error='请使用边长至少 32 像素、总像素不超过 2400 万的图片。'), 400
                image = ImageOps.exif_transpose(source).convert('RGB')
                image.thumbnail((1800, 1800))
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            return jsonify(error='无法读取图片，请使用有效的 JPG、PNG 或 WebP 文件。'), 400
        try:
            if request.form.get('explain') == '1':
                if startup_error or predictor is not None:
                    raise ValueError(startup_error or '当前模式不支持热力图。')
                from explanation import explain
                explanation = explain(model_holder, image)
                explanation['flower_id'] = FLOWERS[explanation.pop('target_index')]['id']
                return jsonify(explanation=explanation)
            result = predict(image)
        except (FileNotFoundError, ValueError) as exc:
            return jsonify(error=str(exc)), 503
        return jsonify(predictions=result[:3], remaining_predictions=result[3:])

    return app

if __name__ == '__main__':
    print('正在加载并检查模型，请稍候…', flush=True)
    create_app().run(host='127.0.0.1', port=5050, debug=False)
