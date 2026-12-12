"""One feature transformation shared by training and inference."""
import pandas as pd

INPUT_COLUMNS = ['StudyTimeWeekly', 'Absences', 'Tutoring', 'Extracurricular', 'Volunteering']

def build_features(frame):
    values = pd.DataFrame(frame)[INPUT_COLUMNS].astype(float).copy()
    values['StudyTimeAbsences'] = values['StudyTimeWeekly'] * values['Absences']
    values['StudyTimeVolunteering'] = values['StudyTimeWeekly'] * values['Volunteering']
    values['ExtracurricularVolunteering'] = values['Extracurricular'] * values['Volunteering']
    return values
