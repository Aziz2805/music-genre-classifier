import kagglehub
import shutil

kagglehub.login()

path = kagglehub.competition_download('music-genre-classification-from-mel-spectrograms-dl4cv')
shutil.copytree(path, dst="music-genre-classification-from-mel-spectrograms-dl4cv", dirs_exist_ok=True)

print("Data loaded successefully!")