import pandas as pd, numpy as np
import os, sys, re, cv2, json, markdown
from collections import defaultdict, Counter

from PyQt6.QtGui import *
from PyQt6.QtCore import *
from PyQt6.QtWidgets import *

from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.patheffects as pe

PATH = 'Dataset'
PATH = '/media/asem/Workspace/MUFAI - Graduation Project/Dataset/DMD'

QSS = '''
    QMainWindow {
        background-color: #000000;
        border: none;
    }

    QWidget {
        background-color: #101010;
        font-family: Segoe UI;
        color: #CCCCCC;
        border: 1px;
    }

    QTabWidget::pane {
        border: 2px solid #151515;
        font-size: 10px;
        border-radius: 4px;
        background: #151515;
    }
    QTabBar::tab {
        background: #151515;
        font-size: 12px;
        color: #AAAAAA;
        padding: 8px 30px;
        margin: 2px;
        min-width: 100px;
        max-width: 100px;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
    }
    QTabBar::tab:disabled {
        background: #101010;
        color: #101010;
        padding: 8px 30px;
        margin: 2px;
        min-width: 50px;
        max-width: 50px;
        border: none
    }
    QTabBar::tab:hover {
        background: #252525;
        color: #ffffff;
    }
    QTabBar::tab:selected, QTabBar::tab:selected:hover {
        background: #010315;
        color: #ffffff;
        border-bottom: 3px solid #1B5065;
        font-weight: bold;
    }

    QScrollBar:vertical {
        background: #101010;
        width: 6px;
        margin: 0px;
    }
    QScrollBar::handle:vertical {
        background: rgba(255, 255, 255, 40);
        border-radius: 3px;
        min-height: 30px;
    }
    QScrollBar::handle:vertical:hover {
        background: rgba(255, 255, 255, 100);
    }
    QScrollBar::add-line,
    QScrollBar::sub-line {
        height: 0px;
    }
    QScrollBar::add-page,
    QScrollBar::sub-page {
        background: transparent;
    }

    QTableWidget {
        background-color: #0B1220;
        color: #E5E7EB;
        border: 1px solid #1E293B;
        font-size: 11px;
    }
    QHeaderView::section {
        background-color: #010315;
        color: #E5E7EB;
        padding: 10px;
        border: none;
        font-weight: bold;
        font-size: 12px;
    }
    QTableWidget::item {
        padding: 5px;
        border-bottom: 1px solid #1E293B;
    }
    QTableWidget::item:hover {
        background-color: #1B5065;
    }

    QTextBrowser {
        background-color: #101010;
        color: #EEEEEE;
        border: none;
        border-radius: 0px;
        font-size: 15px;
    }

    QLineEdit {
        background-color: #010315;
        color: #CCCCCC;
        border: 1px solid #1E293B;
        border-radius: 4px;
        padding: 3px;
        text-align: center;
    }
'''

def parse_dmd(root: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dataset_summaries = []
    all_video_records = []
    actions_objects_i = {}   # intervals of each action / object
    
    sub_datasets = [
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d)) and not d.startswith('_')
    ]

    for branch in sub_datasets:
        sub_path = os.path.join(root, branch)
        actions_frames = defaultdict(int)
        objects_frames = defaultdict(int)

        sub_stats = {
            'title': branch,
            'n_groups': 0,
            'n_subjects': 0,
            'n_sessions': 0,
            'n_videos': 0,
            'n_annotations': 0,
            'n_frames': 0,
            'n_actions': 0,
            'n_objects': 0,

            '_actions_set': set(),
            '_objects_set': set()   # store unique actions / objects only for the summary table
        }

        groups = [d for d in os.listdir(sub_path) if os.path.isdir(os.path.join(sub_path, d))]
        sub_stats['n_groups'] = len(groups)

        for group in groups:
            group_path = os.path.join(sub_path, group)
            subjects = [d for d in os.listdir(group_path) if os.path.isdir(os.path.join(group_path, d))]
            sub_stats['n_subjects'] += len(subjects)

            for subject in subjects:
                subject_path = os.path.join(group_path, subject)
                sessions = [d for d in os.listdir(subject_path) if os.path.isdir(os.path.join(subject_path, d))]
                sub_stats['n_sessions'] += len(sessions)

                for session in sessions:
                    session_path = os.path.join(subject_path, session)

                    video_groups = {}
                    for file in os.listdir(session_path):
                        filename = file.split('+')[0]

                        if filename not in video_groups:
                            video_groups[filename] = {'rgb': False, 'ir': False, 'json': False, 'json_path': None}

                        if file.endswith('.json'):
                            video_groups[filename]['json'] = True
                            video_groups[filename]['json_path'] = os.path.join(session_path, file)
                            sub_stats['n_annotations'] += 1
                            continue

                        if 'rgb' in file.lower():
                            video_groups[filename]['rgb'] = True
                            sub_stats['n_videos'] += 1
                        elif 'ir' in file.lower():
                            video_groups[filename]['ir'] = True
                            sub_stats['n_videos'] += 1

                    for video, flags in video_groups.items():
                        meta = {
                            'Branch': branch,
                            'Group': group,
                            'Subject': subject,
                            'Session': session,
                            'Video': video,
                            'RGB': flags['rgb'],
                            'IR': flags['ir'],
                            'JSON': flags['json'],
                            'Frames': 0,
                            'Weather': None,
                            'Setup': None,
                            'Gender': None,
                            'Age': None,
                            'Glasses': None,
                            'Actions': [],
                            'Objects': []
                        }

                        if flags['json'] and flags['json_path']:
                            try:
                                with open(flags['json_path'], 'r') as jf:
                                    data = json.load(jf).get('openlabel', {})

                                    meta['Frames'] = data.get('frame_intervals', [{}])[0].get('frame_end', 0)
                                    sub_stats['n_frames'] += meta['Frames'] * 2   # RGB & IR

                                    for ctx in data.get('contexts', {}).get('0', {}).get('context_data', {}).get('text', []):
                                        if ctx['name'] == 'setup':
                                            meta['Setup'] = ctx['val']
                                        elif ctx['name'] == 'weather':
                                            meta['Weather'] = ctx['val']

                                    for _, obj in data.get('objects', {}).items():
                                        if obj.get('type') == 'driver':
                                            obj_d = obj.get('object_data', {})
                                            meta['Age'] = next((n['val'] for n in obj_d.get('num', []) if n['name'] == 'age'), None)
                                            meta['Gender'] = next((t['val'] for t in obj_d.get('text', []) if t['name'] == 'gender'), None)
                                            meta['Glasses'] = next((t['val'] for t in obj_d.get('boolean', []) if t['name'] == 'glasses'), None)
                                            
                                        else:
                                            obj_type = obj.get('type')
                                            if obj_type:
                                                meta['Objects'].append(obj_type)
                                                sub_stats['_objects_set'].add(obj_type)

                                        for interval in obj.get('frame_intervals', []):
                                            frames = interval['frame_end'] - interval['frame_start'] + 1
                                            objects_frames[obj.get('type')] += frames

                                    for _, act in data.get('actions', {}).items():
                                        act_type = act.get('type')
                                        if act_type:
                                            act_name = act_type.split('/')[-1]
                                            meta['Actions'].append(act_name)
                                            sub_stats['_actions_set'].add(act_name)

                                            for interval in act.get('frame_intervals', []):
                                                frames = interval['frame_end'] - interval['frame_start'] + 1
                                                actions_frames[act_name] += frames

                            except Exception as e:
                                print(f"ERROR in {flags['json_path']}: {e}")

                        all_video_records.append(meta)

        sub_stats['n_actions'] = len(sub_stats['_actions_set'])
        sub_stats['n_objects'] = len(sub_stats['_objects_set'])

        sub_stats.pop('_actions_set')
        sub_stats.pop('_objects_set')

        dataset_summaries.append(sub_stats)

        actions_objects_i[branch] = {
            'actions': sorted(actions_frames.items(), key=lambda x: x[1], reverse=True),
            'objects': sorted(objects_frames.items(), key=lambda x: x[1], reverse=True)
        }

    return pd.DataFrame(dataset_summaries), pd.DataFrame(all_video_records), actions_objects_i

class InspectWidget(QWidget):
    def __init__(self):
        super().__init__()

        self.frames_data = {}
        self.actions_map = {}
        self.objects_map = {}
        self.option_wids = {}

        self.cap = None
        self.total = 0

        self.timer = QTimer()
        self.timer.timeout.connect(self.run)

        self.build()

    def build(self):
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(10, 10, 10, 10)
        self.grid.setSpacing(10)
        
        self.grid.setRowStretch(0, 5)
        self.grid.setRowStretch(1, 3)
        self.grid.setColumnStretch(0, 8)
        self.grid.setColumnStretch(1, 3)

        self.screen = QLabel('Select Video File and Annotation JSON to Start. :)')
        self.screen.setStyleSheet('background: #050505; border: 2px solid #151515; color: #303030;')
        self.screen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screen.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.grid.addWidget(self.screen, 0, 0)

        self.QSS = '''
            QPushButton { background: #010315; color: #EEEEEE; border: 1px solid #1E293B; }
            QPushButton:disabled { color: #555555; }
            QPushButton:hover { background: #1B5065; color: #010315; }
            QSlider::groove { height: 8px; background: #010315; border: 1px solid #1E293B; border-radius: 2px;}
            QSlider::handle { background: #CCCCCC; border: 1px solid #202020; width: 10px; height: 10px; margin: -3px 0; border-radius: 5px;}
            QSlider::handle:hover { background: #1B5065; border: 2px solid #010315; }
            QTableWidget { background-color: #0B1220; color: #E5E7EB; border: 1px solid #1E293B; font-size: 11px; }
            QHeaderView::section { background-color: #010315; color: #E5E7EB; padding: 2px; border: none; font-weight: bold; font-size: 11px;}
            QTableWidget::item { padding: 1px; border-bottom: 1px solid #1E293B; }
            QTableWidget::item:hover { background-color: #1B5065; }
        '''
        self.grid.addWidget(self.setup_sidebar(), 0, 1)

        self.states_widget = QFrame()
        self.states_widget.setStyleSheet('background: #151515; border: 2px solid #303030;')
        self.states_grid = QGridLayout(self.states_widget)
        self.grid.addWidget(self.states_widget, 1, 0, 1, 2)

        self.setStyleSheet('QWidget { background-color: #050505; }')

    def setup_sidebar(self):
        def toggle():
            if not self.cap:
                return

            if self.playing:
                self.timer.stop()
                self.play_btn.setText('Play')
                self.playing = False
            else:
                self.timer.start(33)
                self.play_btn.setText('Pause')
                self.playing = True

        def scroll(event):
            move(1 if event.angleDelta().y() > 0 else -1)
           
        def move(step):
            if not self.cap: 
                return
            idx = max(0, int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) + step - 1)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self.slider.setValue(idx)
            self.refresh(manual=False)

        self.btn_frame = QFrame()
        self.btn_frame.setStyleSheet('background: #151515; border-radius: 5px;')
    
        layout = QGridLayout(self.btn_frame)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        for r in range(8):
            layout.setRowStretch(r, 1)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 4)
        layout.setColumnStretch(2, 1)
        
        load_btn = QPushButton('Load')
        load_btn.setMinimumHeight(27)
        load_btn.setStyleSheet(self.QSS)
        load_btn.clicked.connect(self.load_data)
        layout.addWidget(load_btn, 0, 1)

        self.playing = False
        self.play_btn = QPushButton('Play')
        self.play_btn.setDisabled(True)
        self.play_btn.setMinimumHeight(27)
        self.play_btn.setStyleSheet(self.QSS)
        self.play_btn.clicked.connect(toggle)
        layout.addWidget(self.play_btn, 1, 1)

        LBL_QSS = 'color: #CCCCCC; font-family: Consolas; font-size: 15px; font-weight: bold;'

        self.count_lbl = QLabel('0000 / 0000')
        self.count_lbl.setStyleSheet(LBL_QSS)
        self.count_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignBottom)
        self.count_lbl.setCursor(Qt.CursorShape.SizeVerCursor)
        self.count_lbl.wheelEvent = scroll
        layout.addWidget(self.count_lbl, 2, 1)

        self.prev_btn = QPushButton('<')
        self.prev_btn.setFixedSize(25, 25)
        self.prev_btn.setStyleSheet(LBL_QSS)
        self.prev_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prev_btn.clicked.connect(lambda: (move(-10)))
        
        self.next_btn = QPushButton('>')
        self.next_btn.setFixedSize(25, 25)
        self.next_btn.setStyleSheet(LBL_QSS)
        self.next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_btn.clicked.connect(lambda: (move(10)))

        layout.addWidget(self.prev_btn, 2, 0, alignment=Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignBottom)
        layout.addWidget(self.next_btn, 2, 2, alignment=Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignBottom)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setDisabled(True)
        self.slider.setStyleSheet(self.QSS)
        self.slider.sliderPressed.connect(self.move_slider)
        self.slider.sliderReleased.connect(self.move_slider)
        self.slider.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.slider, 3, 0, 1, 3, Qt.AlignmentFlag.AlignTop)

        self.table = QTableWidget()
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels(['State', 'Frames'])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setStyleSheet(self.QSS)

        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(False)
        self.table.setSelectionMode(QTreeWidget.SelectionMode.NoSelection)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionsMovable(False)
        self.table.horizontalHeader().setSectionsClickable(False)
        self.table.horizontalHeader().setHighlightSections(False)

        self.table.setColumnWidth(1, 80)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        
        layout.addWidget(self.table, 4, 0, 4, 3)

        return self.btn_frame

    def load_data(self):
        v_path, _ = QFileDialog.getOpenFileName(self, 'Video', '', 'Videos (*.mp4 *.avi)')

        if not v_path: return

        v_dir = os.path.dirname(v_path)
        v_name = os.path.basename(v_path)
        v_id = os.path.splitext(v_name)[0].split('+')[0]

        j_path = None
        for f in os.listdir(v_dir):
            if f.endswith('.json') and f.split('+')[0] == v_id:
                j_path = os.path.join(v_dir, f)
                break

        if not j_path:
            j_path, _ = QFileDialog.getOpenFileName(self, 'JSON', '', 'JSON (*.json)')
            if not j_path: return

        self.cap = cv2.VideoCapture(v_path)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.slider.setRange(0, self.total - 1)
            
        with open(j_path, 'r') as f:
            data = json.load(f).get('openlabel', {})
            self.frames_data = data.get('frames', {})
            self.setup_states(data.get('actions', {}), data.get('objects', {}))
            self.build_table(data.get('actions', {}), data.get('objects', {}))

        self.refresh()

    def setup_states(self, actions, objects, row_len=5):
        for i in reversed(range(self.states_grid.count())):
            w = self.states_grid.itemAt(i).widget()
            if w: w.setParent(None)

        self.option_wids = {}
        self.actions_map = {}
        self.objects_map = {}

        groups = {}

        for uid, info in actions.items():
            fullname = info.get('type', info.get('name', f'misc/{uid}'))
            self.actions_map[uid] = fullname

            parts = fullname.split('/')
            groups.setdefault(parts[0], []).append((fullname, parts[1]))

        for oid, info in objects.items():
            obj_type = info.get('type', info.get('name', str(oid)))
            full_name = f'objects/{obj_type}'
            self.objects_map[oid] = full_name
            groups.setdefault('objects', []).append((full_name, obj_type))

        grid_row = 0
        for category, items in groups.items():
            rows_needed = (len(items) + row_len - 1) // row_len

            category_lbl = QLabel(category)
            category_lbl.setStyleSheet('''
                background-color: #010315; 
                color: #1B5065; 
                border: 2px solid #1B5065; 
                border-radius: 4px;
                padding: 1px 4px;
                font-weight: bold; 
                font-size: 12px;
            ''')
            category_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.states_grid.addWidget(category_lbl, grid_row, 0, rows_needed, 1)

            for idx, (full_id, val_text) in enumerate(items):
                r = grid_row + (idx // row_len)
                c = (idx % row_len) + 1

                lbl = QLabel(val_text)
                lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                lbl.setMinimumHeight(25)
                lbl.setStyleSheet(
                    'background-color:#202020; color:#606060; '
                    'border:1px solid #404040; border-radius:6px; font-size:10px;'
                )

                self.states_grid.addWidget(lbl, r, c)
                self.option_wids[full_id] = lbl

            grid_row += rows_needed

    def build_table(self, actions, objects):
        def sort_key(item):
            type, name, frames = item
            return (0, name.split('/')[0], -frames) if type == 'action' else (1, 0, -frames)

        self.table.clearContents()
        self.table.setRowCount(0)

        items = []

        for uid, info in actions.items():
            name = info.get('type', info.get('name', f'misc/{uid}'))
            frames = sum(interval.get('frame_end',0) - interval.get('frame_start',0) + 1
                        for interval in info.get('frame_intervals', []))
            items.append(('action', name, frames))

        for oid, info in objects.items():
            obj_name = info.get('type', info.get('name', str(oid)))
            frames = sum(interval.get('frame_end',0) - interval.get('frame_start',0) + 1
                        for interval in info.get('frame_intervals', []))
            items.append(('object', f'object/{obj_name}', frames))

        items.sort(key=sort_key)

        self.table.setRowCount(len(items))
        for row, (_, name, frames) in enumerate(items):
            state_item = QTableWidgetItem(name)
            state_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, 0, state_item)

            frame_item = QTableWidgetItem(str(frames))
            frame_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, 1, frame_item)
        self.play_btn.setEnabled(True)
        self.slider.setEnabled(True)

    def refresh(self, manual=False):
        if not self.cap:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        if not manual:
            self.slider.setValue(idx)

        self.count_lbl.setText(f'{idx:04d} / {self.total:04d}')

        active_full_names = set()
        if str(idx) in self.frames_data:
            frame_data = self.frames_data[str(idx)]

            for aid in frame_data.get('actions', {}):
                full_name = self.actions_map.get(aid)
                if full_name:
                    active_full_names.add(full_name)

            for oid in frame_data.get('objects', {}):
                full_name = self.objects_map.get(oid)
                if full_name:
                    active_full_names.add(full_name)

        for full_name, widget in self.option_wids.items():
            if full_name in active_full_names:
                widget.setStyleSheet(
                    'background-color: #18a8e0; color: #010315; '
                    'border: 1.5px solid #010315; border-radius: 6px; font-weight: bold;'
                )
            else:
                widget.setStyleSheet(
                    'background-color: #202020; color: #606060; '
                    'border: 1px solid #404040; border-radius: 6px'
                )

        rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_h, img_w, ch = rgb_img.shape

        canvas_w = self.screen.width()
        canvas_h = self.screen.height()
        if canvas_w == 0 or canvas_h == 0: return

        scale = min(canvas_w / img_w, canvas_h / img_h)
        self.screen.setPixmap(
            QPixmap.fromImage(
                QImage(
                    rgb_img.data,
                    img_w, img_h, ch * img_w,
                    QImage.Format.Format_RGB888
                    )
                ).scaled(
                    int(img_w * scale), int(img_h * scale),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                    )
                )

    def move_slider(self):
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.slider.value())
            self.refresh(True)

    def run(self):
        self.refresh()
        if self.slider.value() >= self.total - 1:
            self.timer.stop()

class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setStyleSheet(QSS)
        self.setWindowTitle('Lynx DMS - DMD Preview')
        self.setMinimumSize(1000, 600)
        self.showMaximized()

        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        self.setCentralWidget(QWidget())
        self.centralWidget().setLayout(layout)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self.show_dashboard()
        self.tabs.setCurrentIndex(1)

    def show_inspect(self):
        self.tabs.insertTab(0, InspectWidget(), 'Inspect')

    def show_dashboard(self):
        def process():
            self.df_summary, self.df_videos, self.intervals = parse_dmd(PATH)

        def trace():
            if self.df_summary is None:
                QTimer.singleShot(250, trace)
            else:
                try:
                    table_df = self.df_summary.copy()
                    table_df.loc[' '] = table_df.select_dtypes(include=[np.int64]).sum()
                except:
                    table_df.iloc[-1, 0] = ' '
                    self.process_lbl.setText('No Data Found')
                    self.process_lbl.setStyleSheet('font-size: 24px; font-weight: bold; color: #CC1111; letter-spacing: 1px;')
                    return

                self.process_lbl.hide()
                
                table = QTableWidget()
                self._setup_table(table, table_df)

                for r in range(len(table_df)):
                    for c in range(len(table_df.columns)):
                        item = QTableWidgetItem(str(table_df.iloc[r, c]).split('.')[0])
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                        if c == 0 or r == len(table_df) - 1:
                            font = item.font()
                            font.setBold(True)
                            font.setPointSize(10)
                            item.setFont(font)

                        table.setItem(r, c, item)

                layout.addWidget(table, 0, 0, 1, 4)

                for r, cols in {
                        1: ['n_groups', 'n_sessions', 'n_subjects', 'n_videos'],
                        2: ['n_frames', 'n_actions', 'n_objects']
                    }.items():
                    for idx, col in enumerate(cols):
                        layout.addWidget(
                            self._plot(
                                x=self.df_summary['title'],
                                y=self.df_summary[col],
                                c=col,
                                l=self.df_summary[col].max(),
                            ), r, idx)

                session_counts = self.df_videos['Session'].value_counts().sort_index()

                layout.addWidget(
                    self._plot(
                        x=session_counts.index,
                        y=session_counts.values,
                        c='n_sessions',
                        l=session_counts.values.max(),
                    ), 2, 3)

                self.tabs.insertTab(0, InspectWidget(), 'Inspect')

                for t in self.df_summary['title'].values:
                    self.show_branch(t.title())

                self.break_tap()

                self.show_md('README', fr'{PATH}/_utils/README.md')
                self.show_md('REPORT', fr'{PATH}/_utils/REPORT.md')

                self.break_tap()

                for t in self.df_summary['title'].values:
                    self.show_md(f'{t.title()} MD', fr'{PATH}/{t}/README-{t.title()}.md')

                self.break_tap()
                
        widget = QWidget()
        layout = QGridLayout(widget)
        
        layout.setSpacing(0)
        layout.setRowStretch(0, 1)
        layout.setRowStretch(1, 1)
        layout.setRowStretch(2, 1)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(2, 1)
        layout.setColumnStretch(3, 1)

        self.process_lbl = QLabel('Processing Dataset')
        self.process_lbl.setStyleSheet('font-size: 24px; font-weight: bold; color: #CCCCCC; letter-spacing: 1px;')
        layout.addWidget(self.process_lbl, 0, 0, 3, 4, alignment=Qt.AlignmentFlag.AlignCenter)

        self.df_summary = None
        QTimer.singleShot(2000, process)
        trace()

        self.tabs.addTab(widget, 'DMD Dashboard')

    def show_branch(self, title):
        widget = QWidget()
        layout = QGridLayout(widget)

        layout.setSpacing(10)
        layout.setRowStretch(0, 1)
        layout.setRowStretch(1, 0)
        layout.setRowStretch(2, 1)
        layout.setRowStretch(3, 1)
        for i in range(8):
            layout.setColumnStretch(i, 1)

        table = QTableWidget()
        table_df = self.df_videos[self.df_videos['Branch'] == title.lower()]
        self._setup_table(table, table_df)
        layout.addWidget(table, 0, 0, 1, 8)

        view_box = QLineEdit()
        view_box.setReadOnly(True)
        
        view_box.setReadOnly(True)
        view_box.setFont(QFont('Arial', 8, QFont.Weight.Bold))
        view_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(view_box, 1, 0, 1, 8)

        table.itemClicked.connect(lambda item, box=view_box: box.setText(f'{item.text()}'))

        for r in range(len(table_df)):
            for c in range(len(table_df.columns)):
                item = QTableWidgetItem(str(table_df.iloc[r, c]).split('.')[0])
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(r, c, item)

        items = [*self.intervals[title.lower()]['actions'], *self.intervals[title.lower()]['objects']]

        if title.endswith('n'):
            wids_idx = [
                (2, 0, 1, 6), (2, 6, 2, 2),
                (3, 2, 1, 2), (3, 0), (3, 1), (3, 4), (3, 5)
            ]
        else:
            wids_idx = [
                (2, 0, 1, 3), (2, 3, 1, 3),
                (2, 6, 1, 2), (3, 0, 1, 2), (3, 2, 1, 2), (3, 4, 1, 2), (3, 6, 1, 2)
            ]
            
        layout.addWidget(self._plot_videos(table_df), *wids_idx[0])
        layout.addWidget(self._plot_intervals(items), *wids_idx[1])
        layout.addWidget(self._plot_hist(table_df, 'Age', 'Drivers Age : Count'), *wids_idx[2])
        for i, c in enumerate(['Weather', 'Setup', 'Gender', 'Glasses'], start=3):
            layout.addWidget(self._plot_pie(table_df, c), *wids_idx[i])
    
        self.tabs.addTab(widget, f'{title}')

    def show_md(self, title, path):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        readme_box = QTextBrowser()

        readme_box.setOpenLinks(False)
        readme_box.anchorClicked.connect(
            lambda url: readme_box.scrollToAnchor(url.fragment()) if url.fragment() else None
        )

        with open(path, 'r', encoding='utf-8') as f:
            readme_box.setHtml(
                re.sub(   #* Center Images
                    pattern=r'<img([^>]+)>',
                    repl=r'<p align="center"><img\1></p>',
                    string=markdown.markdown(
                        text=re.sub(   #* Replace Images URLs with Path
                            pattern=r'!\[([^\]]*)\]\(([^)]+)\)',
                            repl=lambda m: f'![{m.group(1)}](_utils/Images/{m.group(2).split("/")[-1]})',
                            string=f.read()
                        ),
                        extensions=['fenced_code', 'tables', 'toc']
                    )
            ))

        layout.addWidget(readme_box)
        self.tabs.addTab(widget, title)

    def break_tap(self, title=''):
        idx = self.tabs.addTab(QWidget(), title)
        self.tabs.setTabEnabled(idx, False)

    def _setup_table(self, table, table_df):
        table.setRowCount(len(table_df))
        table.setColumnCount(len(table_df.columns))
        table.setHorizontalHeaderLabels(table_df.columns)
        
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setShowGrid(False)
        table.setAlternatingRowColors(False)
        
        table.setSelectionMode(QTreeWidget.SelectionMode.NoSelection)
        table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        header = table.horizontalHeader()
        header.setFixedHeight(42)
        header.setSectionsMovable(False)
        header.setSectionsClickable(False)
        header.setHighlightSections(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(38)

    def _plot(self, x, y, c, l):
        fig = Figure(figsize=(2, 2), facecolor='#101010')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#010315')

        ax.plot(x, y, linestyle=':', color='#1B5065', alpha=0.8, linewidth=1)
        ax.scatter(x, y, color='#1B5065', s=20, edgecolors='white')

        ax.set_ylabel(c, color='#CCCCCC', fontsize=7)
        ax.set_ylim(0, l + (l * 0.2))

        ax.grid(True, which='major', color='#252525', linestyle=':', linewidth=0.6)

        ax.minorticks_on()
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))

        ax.grid(True, which='minor', color='#1A1A1A', linestyle=':', linewidth=0.4)

        ax.tick_params(axis='x', colors='#CCCCCC', labelsize=8)
        ax.tick_params(axis='y', colors='#CCCCCC', labelsize=7)

        for spine in ax.spines.values():
            spine.set_edgecolor('#CCCCCC')

        return FigureCanvas(fig)

    def _plot_videos(self, table_df):
        y = table_df['Frames'].values
        n = len(y)
        x = np.arange(n)

        fig = Figure(figsize=(1, 1), facecolor='#101010')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#010315')

        ax.bar(x, y, width=0.75, color='#1B5065', alpha=0.85, edgecolor='white', linewidth=0.15)

        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0, y.max() * 1.2)

        ax.set_xlabel('Video : Total Frames', color='#CCCCCC', fontsize=8)
        ax.set_ylabel('')

        ax.set_xticks([])
        ax.tick_params(axis='x', length=0)

        ax.grid(True, which='major', axis='y', color='#252525', linestyle=':', linewidth=0.6)

        ax.minorticks_on()
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(True, which='minor', axis='y', color='#1A1A1A', linestyle=':', linewidth=0.4)

        ax.tick_params(axis='y', colors='#CCCCCC', labelsize=7)

        for spine in ax.spines.values():
            spine.set_edgecolor('#CCCCCC')
            
        canvas = FigureCanvas(fig) 
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        return canvas

    def _plot_intervals(self, items):
        labels = [k for k, _ in items]
        values = [v for _, v in items]

        fig = Figure(figsize=(1, 1), facecolor='#101010')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#010315')

        y = np.arange(len(labels))

        ax.barh(
            y, values,
            height=0.75,
            color='#1B5065',
            alpha=0.85,
            edgecolor='white',
            linewidth=0.15
        )

        ax.invert_yaxis()
        ax.set_yticks([])

        x_max = max(values) if values else 0
        label_x = x_max * 1.02

        for i, label in enumerate(labels):
            ax.text(
                label_x, y[i],
                label,
                color='#CCCCCC',
                fontsize=6,
                verticalalignment='center',
                horizontalalignment='right'
            )

        ax.grid(True, axis='x', color='#252525', linestyle=':', linewidth=0.6)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(True, which='minor', axis='x', color='#1A1A1A', linestyle=':', linewidth=0.4)

        ax.tick_params(axis='x', colors='#CCCCCC', labelsize=7)
        ax.tick_params(axis='y', length=0)

        for spine in ax.spines.values():
            spine.set_edgecolor('#CCCCCC')
            spine.set_linewidth(0.6)

        ax.margins(y=0.02)

        canvas = FigureCanvas(fig)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        return canvas

    def _plot_hist(self, table_df, c, l):
        fig = Figure(figsize=(1, 1), facecolor='#101010')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#010315')

        data = table_df[c].dropna().to_numpy()
    
        if np.issubdtype(data.dtype, np.number):
            counts, bins = np.histogram(data, bins=10)
            centers = (bins[:-1] + bins[1:]) / 2
            x_labels = None
        else:
            unique_vals = sorted(np.unique(data))
            encode_map = {val: i for i, val in enumerate(unique_vals)}

            counts = np.bincount(np.array([encode_map[val] for val in data]), minlength=len(encode_map))
            centers = np.arange(len(encode_map))
            x_labels = [None]*len(encode_map)
            for k, v in encode_map.items():
                x_labels[v] = k

        ax.plot(
            centers, counts,
            linestyle=':',
            color='#1B5065',
            alpha=0.8,
            linewidth=1
        )

        ax.scatter(
            centers, counts,
            color='#1B5065',
            s=20,
            edgecolors='white',
            linewidths=0.5,
            zorder=3
        )

        ax.set_ylabel(l, color='#CCCCCC', fontsize=7)
        if x_labels is not None:
            ax.set_xticks(centers)
            ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=7, color='#CCCCCC')
        else:
            ax.tick_params(axis='x', colors='#CCCCCC', labelsize=7)

        ax.grid(True, axis='x', color='#252525', linestyle=':', linewidth=0.6)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(True, which='minor', axis='x', color='#1A1A1A', linestyle=':', linewidth=0.4)

        ax.tick_params(axis='y', colors='#CCCCCC', labelsize=7, length=0)
        ax.set_ylim(bottom=0)

        for spine in ax.spines.values():
            spine.set_edgecolor('#CCCCCC')
            spine.set_linewidth(0.6)

        ax.margins(y=0.05)

        canvas = FigureCanvas(fig)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        return canvas

    def _plot_pie(self, table_df, c):
        values = table_df[c].dropna().tolist()
        counts = Counter(values)

        labels = list(counts.keys())
        sizes = np.array(list(counts.values()))

        COLOR_MAP = {
            'Male'  : '#0D00FF',
            'Female': '#FF0077',
             True   : '#19C310',
             False  : '#C31010',
            'Sunny' : '#F2B705',
            'Rainy' : '#2F6DAE',
            'Cloudy': '#7A7A7A',
            'Car Moving' : '#1B8628',
            'Car Stopped': '#861B1B',
            'Simulator'  : '#1B4486',
        }

        colors = [COLOR_MAP.get(lbl, '#3A3A3A') for lbl in labels]

        fig = Figure(figsize=(3, 3), facecolor='#101010')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#010315')

        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            colors=colors,
            startangle=90,
            shadow=True,
            autopct=lambda p: f'{p:.1f}%' if p >= 3 else '',
            pctdistance=0.40,
            labeldistance=0.65,
            wedgeprops={
                'edgecolor': '#E0E0E0',
                'linewidth': 0.2
            }
        )

        for at in [*autotexts, *texts]:
            at.set_color('#FFFFFF')
            at.set_fontsize(6 - (1 if at in autotexts else 0))
            at.set_weight('bold')
            at.set_path_effects([pe.withStroke(linewidth=1.1, foreground='#000000')])

        ax.set_title(c, color='#CCCCCC', fontsize=7, pad=1)
        ax.axis('equal')

        canvas = FigureCanvas(fig)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        return canvas

if __name__ == '__main__':
    app = QApplication(sys.argv)
    App()
    sys.exit(app.exec())
