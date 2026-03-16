from flask import Flask, render_template, request
import os
from predict import predict_video

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():

    result = None

    if request.method == "POST":
        file = request.files["video"]
        path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(path)

        result = predict_video(path)

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)