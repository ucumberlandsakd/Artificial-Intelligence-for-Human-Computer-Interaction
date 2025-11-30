from flask import Flask, render_template, request
from recommender import df, recommend

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    movies = df["title"].tolist()
    recommendations = []

    if request.method == "POST":
        movie = request.form.get("movie")
        recommendations = recommend(movie)

    return render_template("index.html", movies=movies, recs=recommendations)

if __name__ == "__main__":
    app.run(debug=True)
