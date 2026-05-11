from django.urls import path
from . import views
from .api import sentiment_api

urlpatterns = [
    path("", views.home),
    path("predict/", views.predict),
    path("dashboard/", views.dashboard),
    path("api/sentiment/", sentiment_api),
    path("upload/",views.upload_csv),
    path("download-csv/", views.download_csv),
    path("history/", views.history),
path("csv-history/", views.csv_history),
]