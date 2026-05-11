import pandas as pd
from django.http import HttpResponse
from django.shortcuts import render
from .bert_model import bert_predict
from .ml_model import ml_predict
from .models import ReviewHistory
from .utils import process_csv
from django.contrib.auth.decorators import login_required
from .models import CSVUpload, CSVPrediction
from .utils import process_csv
from django.db.models import Count

@login_required
def csv_history(request):

    uploads = CSVUpload.objects.filter(user=request.user)

    upload_data = []

    for u in uploads:

        predictions = u.csvprediction_set.all()

        stats = u.csvprediction_set.values('sentiment').annotate(total=Count('sentiment'))

        sentiment_map = {"Positive": 0, "Negative": 0, "Neutral": 0}

        for s in stats:
            sentiment_map[s['sentiment']] = s['total']

        upload_data.append({
            "upload": u,
            "data": sentiment_map,
            "predictions": predictions
        })

    return render(request, "csv_history.html", {
        "upload_data": upload_data
    })

@login_required
def upload_csv(request):

    results = []
    download_ready = False

    if request.method == "POST" and request.FILES.get("csv_file"):

        file = request.FILES["csv_file"]

        # SAVE UPLOAD
        upload_obj = CSVUpload.objects.create(
            user=request.user,
            file_name=file.name
        )

        # PROCESS CSV
        df_results = process_csv(file)

        # SAVE PREDICTIONS
        for r in df_results:

            CSVPrediction.objects.create(
                user=request.user,
                upload=upload_obj,
                review_text=r["text"],
                sentiment=r["sentiment"],
                confidence=r["confidence"],
                model_used="bert"
            )

        results = df_results

        # CREATE DATAFRAME
        df = pd.DataFrame(results)

        # SAVE CSV
        output_path = "analyzed_results.csv"

        df.to_csv(output_path, index=False)

        request.session["download_file"] = output_path

        download_ready = True

    return render(request, "upload.html", {
        "results": results,
        "download_ready": download_ready
    })


@login_required
def download_csv(request):

    file_path = request.session.get("download_file")

    if not file_path:
        return HttpResponse("No file available.")

    with open(file_path, "rb") as f:

        response = HttpResponse(
            f.read(),
            content_type="text/csv"
        )

        response['Content-Disposition'] = 'attachment; filename="analyzed_results.csv"'

        return response
    

@login_required
def history(request):
    data = ReviewHistory.objects.filter(user=request.user).order_by('-created_at')

    return render(request, "history.html", {
        "history": data
    })


def home(request):
    return render(request, "home.html")




def predict(request):
    if request.method == "POST":
        text = request.POST["review"]
        model_type = request.POST.get("model", "bert")
        
        # Validate input - check if empty or whitespace only
        if not text or text.strip() == "":
            return render(request, "home.html", {
                "error": "Please enter a review before analyzing."
            })

        try:
            if model_type == "bert":
                sentiment, score = bert_predict(text)
            else:
                print(f"ML model input: {text}")
                sentiment, score = ml_predict(text)
                print(f"ML model output: sentiment={sentiment}, score={score}")
        except Exception as e:
            print(f"Error in {model_type} model: {e}")
            return render(request, "home.html", {
                "error": f"Error processing with {model_type} model: {str(e)}"
            })

        # SAVE HISTORY (ONLY IF LOGGED IN)
        if request.user.is_authenticated:
            ReviewHistory.objects.create(
                user=request.user,
                review_text=text,
                sentiment=sentiment,
                confidence=score,
                model_used=model_type
            )

        return render(request, "home.html", {
            "sentiment": sentiment,
            "score": score
        })

from django.contrib.auth.decorators import login_required
from django.db.models import Count
from .models import ReviewHistory

@login_required
def dashboard(request):

    user_data = ReviewHistory.objects.filter(user=request.user)

    total = user_data.count()

    positive = user_data.filter(sentiment="Positive").count()
    negative = user_data.filter(sentiment="Negative").count()
    neutral = user_data.filter(sentiment="Neutral").count()

    recent = user_data.order_by('-created_at')[:5]

    return render(request, "dashboard.html", {
        "total": total,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "recent": recent,
        "bert_accuracy": 93,
        "svm_accuracy": 89,
    })