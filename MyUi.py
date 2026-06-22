# -*- coding: utf-8 -*-
import os
import sys
import traceback
# 图像处理模块
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
# PyQt5
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QMainWindow, QApplication, QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage, qRed, qGreen, qBlue
from PyQt5.QtCore import Qt


# ===================== UI界面类（你提供的完整UI） =====================
class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1265, 873)
        MainWindow.setMaximumSize(QtCore.QSize(10000, 10000))
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        self.horizontalLayout_15 = QtWidgets.QHBoxLayout(self.centralwidget)
        self.horizontalLayout_15.setObjectName("horizontalLayout_15")
        self.horizontalLayout_14 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_14.setObjectName("horizontalLayout_14")
        self.verticalLayout_14 = QtWidgets.QVBoxLayout()
        self.verticalLayout_14.setObjectName("verticalLayout_14")
        spacerItem = QtWidgets.QSpacerItem(20, 58, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_14.addItem(spacerItem)
        self.line_14 = QtWidgets.QFrame(self.centralwidget)
        self.line_14.setFrameShape(QtWidgets.QFrame.VLine)
        self.line_14.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_14.setObjectName("line_14")
        self.verticalLayout_14.addWidget(self.line_14)
        self.verticalLayout_6 = QtWidgets.QVBoxLayout()
        self.verticalLayout_6.setObjectName("verticalLayout_6")
        self.horizontalLayout_5 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_5.setObjectName("horizontalLayout_5")
        self.line_7 = QtWidgets.QFrame(self.centralwidget)
        self.line_7.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_7.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_7.setObjectName("line_7")
        self.horizontalLayout_5.addWidget(self.line_7)
        self.text_6 = QtWidgets.QLabel(self.centralwidget)
        self.text_6.setObjectName("text_6")
        self.horizontalLayout_5.addWidget(self.text_6)
        self.line_8 = QtWidgets.QFrame(self.centralwidget)
        self.line_8.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_8.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_8.setObjectName("line_8")
        self.horizontalLayout_5.addWidget(self.line_8)
        self.verticalLayout_6.addLayout(self.horizontalLayout_5)
        self.verticalLayout_5 = QtWidgets.QVBoxLayout()
        self.verticalLayout_5.setObjectName("verticalLayout_5")
        self.horizontalLayout_6 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_6.setObjectName("horizontalLayout_6")
        self.Corrosion = QtWidgets.QPushButton(self.centralwidget)
        self.Corrosion.setObjectName("Corrosion")
        self.horizontalLayout_6.addWidget(self.Corrosion)
        self.Expansion = QtWidgets.QPushButton(self.centralwidget)
        self.Expansion.setObjectName("Expansion")
        self.horizontalLayout_6.addWidget(self.Expansion)
        self.verticalLayout_5.addLayout(self.horizontalLayout_6)
        self.horizontalLayout_7 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_7.setObjectName("horizontalLayout_7")
        self.Open = QtWidgets.QPushButton(self.centralwidget)
        self.Open.setObjectName("Open")
        self.horizontalLayout_7.addWidget(self.Open)
        self.Close = QtWidgets.QPushButton(self.centralwidget)
        self.Close.setObjectName("Close")
        self.horizontalLayout_7.addWidget(self.Close)
        self.verticalLayout_5.addLayout(self.horizontalLayout_7)
        self.verticalLayout_6.addLayout(self.verticalLayout_5)
        self.verticalLayout_14.addLayout(self.verticalLayout_6)
        spacerItem1 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_14.addItem(spacerItem1)
        self.verticalLayout_9 = QtWidgets.QVBoxLayout()
        self.verticalLayout_9.setObjectName("verticalLayout_9")
        self.horizontalLayout_8 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_8.setObjectName("horizontalLayout_8")
        self.line_5 = QtWidgets.QFrame(self.centralwidget)
        self.line_5.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_5.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_5.setObjectName("line_5")
        self.horizontalLayout_8.addWidget(self.line_5)
        self.text_7 = QtWidgets.QLabel(self.centralwidget)
        self.text_7.setObjectName("text_7")
        self.horizontalLayout_8.addWidget(self.text_7)
        self.line_6 = QtWidgets.QFrame(self.centralwidget)
        self.line_6.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_6.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_6.setObjectName("line_6")
        self.horizontalLayout_8.addWidget(self.line_6)
        self.verticalLayout_9.addLayout(self.horizontalLayout_8)
        self.horizontalLayout_9 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_9.setObjectName("horizontalLayout_9")
        self.verticalLayout_7 = QtWidgets.QVBoxLayout()
        self.verticalLayout_7.setObjectName("verticalLayout_7")
        self.Roberts = QtWidgets.QPushButton(self.centralwidget)
        self.Roberts.setObjectName("Roberts")
        self.verticalLayout_7.addWidget(self.Roberts)
        self.Sobel = QtWidgets.QPushButton(self.centralwidget)
        self.Sobel.setObjectName("Sobel")
        self.verticalLayout_7.addWidget(self.Sobel)
        self.LoG = QtWidgets.QPushButton(self.centralwidget)
        self.LoG.setObjectName("LoG")
        self.verticalLayout_7.addWidget(self.LoG)
        self.horizontalLayout_9.addLayout(self.verticalLayout_7)
        self.verticalLayout_8 = QtWidgets.QVBoxLayout()
        self.verticalLayout_8.setObjectName("verticalLayout_8")
        self.Prewitt = QtWidgets.QPushButton(self.centralwidget)
        self.Prewitt.setObjectName("Prewitt")
        self.verticalLayout_8.addWidget(self.Prewitt)
        self.Laplacian = QtWidgets.QPushButton(self.centralwidget)
        self.Laplacian.setObjectName("Laplacian")
        self.verticalLayout_8.addWidget(self.Laplacian)
        self.Canny = QtWidgets.QPushButton(self.centralwidget)
        self.Canny.setObjectName("Canny")
        self.verticalLayout_8.addWidget(self.Canny)
        self.horizontalLayout_9.addLayout(self.verticalLayout_8)
        self.verticalLayout_9.addLayout(self.horizontalLayout_9)
        self.verticalLayout_14.addLayout(self.verticalLayout_9)
        spacerItem2 = QtWidgets.QSpacerItem(20, 78, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_14.addItem(spacerItem2)
        self.verticalLayout_12 = QtWidgets.QVBoxLayout()
        self.verticalLayout_12.setObjectName("verticalLayout_12")
        self.horizontalLayout_10 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_10.setObjectName("horizontalLayout_10")
        self.line_9 = QtWidgets.QFrame(self.centralwidget)
        self.line_9.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_9.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_9.setObjectName("line_9")
        self.horizontalLayout_10.addWidget(self.line_9)
        self.text_5 = QtWidgets.QLabel(self.centralwidget)
        self.text_5.setObjectName("text_5")
        self.horizontalLayout_10.addWidget(self.text_5)
        self.line_10 = QtWidgets.QFrame(self.centralwidget)
        self.line_10.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_10.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_10.setObjectName("line_10")
        self.horizontalLayout_10.addWidget(self.line_10)
        self.verticalLayout_12.addLayout(self.horizontalLayout_10)
        self.horizontalLayout_12 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_12.setObjectName("horizontalLayout_12")
        self.Import = QtWidgets.QPushButton(self.centralwidget)
        self.Import.setObjectName("Import")
        self.horizontalLayout_12.addWidget(self.Import)
        self.Save = QtWidgets.QPushButton(self.centralwidget)
        self.Save.setObjectName("Save")
        self.horizontalLayout_12.addWidget(self.Save)
        self.verticalLayout_12.addLayout(self.horizontalLayout_12)
        self.horizontalLayout_11 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_11.setObjectName("horizontalLayout_11")
        self.verticalLayout_10 = QtWidgets.QVBoxLayout()
        self.verticalLayout_10.setObjectName("verticalLayout_10")
        self.label_1 = QtWidgets.QLabel(self.centralwidget)
        self.label_1.setObjectName("label_1")
        self.verticalLayout_10.addWidget(self.label_1)
        self.label_2 = QtWidgets.QLabel(self.centralwidget)
        self.label_2.setObjectName("label_2")
        self.verticalLayout_10.addWidget(self.label_2)
        self.label_3 = QtWidgets.QLabel(self.centralwidget)
        self.label_3.setObjectName("label_3")
        self.verticalLayout_10.addWidget(self.label_3)
        self.label_4 = QtWidgets.QLabel(self.centralwidget)
        self.label_4.setObjectName("label_4")
        self.verticalLayout_10.addWidget(self.label_4)
        self.horizontalLayout_11.addLayout(self.verticalLayout_10)
        self.verticalLayout_11 = QtWidgets.QVBoxLayout()
        self.verticalLayout_11.setObjectName("verticalLayout_11")
        self.Label_H = QtWidgets.QLabel(self.centralwidget)
        self.Label_H.setObjectName("Label_H")
        self.verticalLayout_11.addWidget(self.Label_H)
        self.Label_W = QtWidgets.QLabel(self.centralwidget)
        self.Label_W.setObjectName("Label_W")
        self.verticalLayout_11.addWidget(self.Label_W)
        self.Label_T = QtWidgets.QLabel(self.centralwidget)
        self.Label_T.setObjectName("Label_T")
        self.verticalLayout_11.addWidget(self.Label_T)
        self.Label_Type = QtWidgets.QLabel(self.centralwidget)
        self.Label_Type.setObjectName("Label_Type")
        self.verticalLayout_11.addWidget(self.Label_Type)
        self.horizontalLayout_11.addLayout(self.verticalLayout_11)
        self.verticalLayout_12.addLayout(self.horizontalLayout_11)
        self.verticalLayout_14.addLayout(self.verticalLayout_12)
        spacerItem3 = QtWidgets.QSpacerItem(20, 58, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_14.addItem(spacerItem3)
        self.horizontalLayout_14.addLayout(self.verticalLayout_14)
        self.line_13 = QtWidgets.QFrame(self.centralwidget)
        self.line_13.setFrameShape(QtWidgets.QFrame.VLine)
        self.line_13.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_13.setObjectName("line_13")
        self.horizontalLayout_14.addWidget(self.line_13)
        self.verticalLayout_13 = QtWidgets.QVBoxLayout()
        self.verticalLayout_13.setObjectName("verticalLayout_13")
        self.horizontalLayout_27 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_27.setObjectName("horizontalLayout_27")
        self.line_23 = QtWidgets.QFrame(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.line_23.sizePolicy().hasHeightForWidth())
        self.line_23.setSizePolicy(sizePolicy)
        self.line_23.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_23.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_23.setObjectName("line_23")
        self.horizontalLayout_27.addWidget(self.line_23)
        self.text_3 = QtWidgets.QLabel(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.text_3.sizePolicy().hasHeightForWidth())
        self.text_3.setSizePolicy(sizePolicy)
        self.text_3.setObjectName("text_3")
        self.horizontalLayout_27.addWidget(self.text_3)
        self.line_24 = QtWidgets.QFrame(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.line_24.sizePolicy().hasHeightForWidth())
        self.line_24.setSizePolicy(sizePolicy)
        self.line_24.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_24.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_24.setObjectName("line_24")
        self.horizontalLayout_27.addWidget(self.line_24)
        self.verticalLayout_13.addLayout(self.horizontalLayout_27)
        self.PicBefore = QtWidgets.QLabel(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.PicBefore.sizePolicy().hasHeightForWidth())
        self.PicBefore.setSizePolicy(sizePolicy)
        self.PicBefore.setText("")
        self.PicBefore.setObjectName("PicBefore")
        self.verticalLayout_13.addWidget(self.PicBefore)
        self.horizontalLayout_28 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_28.setObjectName("horizontalLayout_28")
        self.line_25 = QtWidgets.QFrame(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.line_25.sizePolicy().hasHeightForWidth())
        self.line_25.setSizePolicy(sizePolicy)
        self.line_25.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_25.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_25.setObjectName("line_25")
        self.horizontalLayout_28.addWidget(self.line_25)
        self.text_4 = QtWidgets.QLabel(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.text_4.sizePolicy().hasHeightForWidth())
        self.text_4.setSizePolicy(sizePolicy)
        self.text_4.setObjectName("text_4")
        self.horizontalLayout_28.addWidget(self.text_4)
        self.line_26 = QtWidgets.QFrame(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.line_26.sizePolicy().hasHeightForWidth())
        self.line_26.setSizePolicy(sizePolicy)
        self.line_26.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_26.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_26.setObjectName("line_26")
        self.horizontalLayout_28.addWidget(self.line_26)
        self.verticalLayout_13.addLayout(self.horizontalLayout_28)
        self.PicAfter = QtWidgets.QLabel(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.PicAfter.sizePolicy().hasHeightForWidth())
        self.PicAfter.setSizePolicy(sizePolicy)
        self.PicAfter.setText("")
        self.PicAfter.setObjectName("PicAfter")
        self.verticalLayout_13.addWidget(self.PicAfter)
        self.verticalLayout_13.setStretch(1, 2)
        self.verticalLayout_13.setStretch(3, 2)
        self.horizontalLayout_14.addLayout(self.verticalLayout_13)
        self.line_15 = QtWidgets.QFrame(self.centralwidget)
        self.line_15.setFrameShape(QtWidgets.QFrame.VLine)
        self.line_15.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_15.setObjectName("line_15")
        self.horizontalLayout_14.addWidget(self.line_15)
        self.verticalLayout_15 = QtWidgets.QVBoxLayout()
        self.verticalLayout_15.setObjectName("verticalLayout_15")
        spacerItem4 = QtWidgets.QSpacerItem(20, 58, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_15.addItem(spacerItem4)
        self.verticalLayout = QtWidgets.QVBoxLayout()
        self.verticalLayout.setObjectName("verticalLayout")
        self.horizontalLayout = QtWidgets.QHBoxLayout()
        self.horizontalLayout.setObjectName("horizontalLayout")
        self.line = QtWidgets.QFrame(self.centralwidget)
        self.line.setFrameShape(QtWidgets.QFrame.HLine)
        self.line.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line.setObjectName("line")
        self.horizontalLayout.addWidget(self.line)
        self.text_1 = QtWidgets.QLabel(self.centralwidget)
        self.text_1.setObjectName("text_1")
        self.horizontalLayout.addWidget(self.text_1)
        self.line_2 = QtWidgets.QFrame(self.centralwidget)
        self.line_2.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_2.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_2.setObjectName("line_2")
        self.horizontalLayout.addWidget(self.line_2)
        self.verticalLayout.addLayout(self.horizontalLayout)
        self.horizontalLayout_2 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_2.setObjectName("horizontalLayout_2")
        self.Grayscale = QtWidgets.QPushButton(self.centralwidget)
        self.Grayscale.setObjectName("Grayscale")
        self.horizontalLayout_2.addWidget(self.Grayscale)
        self.Binarization = QtWidgets.QPushButton(self.centralwidget)
        self.Binarization.setObjectName("Binarization")
        self.horizontalLayout_2.addWidget(self.Binarization)
        self.verticalLayout.addLayout(self.horizontalLayout_2)
        self.verticalLayout_15.addLayout(self.verticalLayout)
        spacerItem5 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_15.addItem(spacerItem5)
        self.verticalLayout_4 = QtWidgets.QVBoxLayout()
        self.verticalLayout_4.setObjectName("verticalLayout_4")
        self.horizontalLayout_4 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_4.setObjectName("horizontalLayout_4")
        self.line_3 = QtWidgets.QFrame(self.centralwidget)
        self.line_3.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_3.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_3.setObjectName("line_3")
        self.horizontalLayout_4.addWidget(self.line_3)
        self.text_2 = QtWidgets.QLabel(self.centralwidget)
        self.text_2.setObjectName("text_2")
        self.horizontalLayout_4.addWidget(self.text_2)
        self.line_4 = QtWidgets.QFrame(self.centralwidget)
        self.line_4.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_4.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_4.setObjectName("line_4")
        self.horizontalLayout_4.addWidget(self.line_4)
        self.verticalLayout_4.addLayout(self.horizontalLayout_4)
        self.horizontalLayout_3 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_3.setObjectName("horizontalLayout_3")
        self.verticalLayout_2 = QtWidgets.QVBoxLayout()
        self.verticalLayout_2.setObjectName("verticalLayout_2")
        self.Histogram = QtWidgets.QPushButton(self.centralwidget)
        self.Histogram.setObjectName("Histogram")
        self.verticalLayout_2.addWidget(self.Histogram)
        self.Mean = QtWidgets.QPushButton(self.centralwidget)
        self.Mean.setObjectName("Mean")
        self.verticalLayout_2.addWidget(self.Mean)
        self.LowPass = QtWidgets.QPushButton(self.centralwidget)
        self.LowPass.setObjectName("LowPass")
        self.verticalLayout_2.addWidget(self.LowPass)
        self.horizontalLayout_3.addLayout(self.verticalLayout_2)
        self.verticalLayout_3 = QtWidgets.QVBoxLayout()
        self.verticalLayout_3.setObjectName("verticalLayout_3")
        self.Equalize = QtWidgets.QPushButton(self.centralwidget)
        self.Equalize.setObjectName("Equalize")
        self.verticalLayout_3.addWidget(self.Equalize)
        self.Median = QtWidgets.QPushButton(self.centralwidget)
        self.Median.setObjectName("Median")
        self.verticalLayout_3.addWidget(self.Median)
        self.HighPass = QtWidgets.QPushButton(self.centralwidget)
        self.HighPass.setObjectName("HighPass")
        self.verticalLayout_3.addWidget(self.HighPass)
        self.horizontalLayout_3.addLayout(self.verticalLayout_3)
        self.verticalLayout_4.addLayout(self.horizontalLayout_3)
        self.verticalLayout_15.addLayout(self.verticalLayout_4)
        self.horizontalLayout_13 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_13.setObjectName("horizontalLayout_13")
        self.line_11 = QtWidgets.QFrame(self.centralwidget)
        self.line_11.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_11.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_11.setObjectName("line_11")
        self.horizontalLayout_13.addWidget(self.line_11)
        self.text_8 = QtWidgets.QLabel(self.centralwidget)
        self.text_8.setObjectName("text_8")
        self.horizontalLayout_13.addWidget(self.text_8)
        self.line_12 = QtWidgets.QFrame(self.centralwidget)
        self.line_12.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_12.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_12.setObjectName("line_12")
        self.horizontalLayout_13.addWidget(self.line_12)
        self.verticalLayout_15.addLayout(self.horizontalLayout_13)
        self.pushButton_4 = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton_4.setObjectName("pushButton_4")
        self.verticalLayout_15.addWidget(self.pushButton_4)
        spacerItem6 = QtWidgets.QSpacerItem(20, 298, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_15.addItem(spacerItem6)
        self.horizontalLayout_14.addLayout(self.verticalLayout_15)
        self.horizontalLayout_15.addLayout(self.horizontalLayout_14)
        MainWindow.setCentralWidget(self.centralwidget)
        self.menubar = QtWidgets.QMenuBar(MainWindow)
        self.menubar.setGeometry(QtCore.QRect(0, 0, 1265, 33))
        self.menubar.setObjectName("menubar")
        MainWindow.setMenuBar(self.menubar)
        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "基础图像处理工具"))
        self.text_6.setText(_translate("MainWindow", "形态学处理"))
        self.Corrosion.setText(_translate("MainWindow", "腐蚀运算"))
        self.Expansion.setText(_translate("MainWindow", "膨胀运算"))
        self.Open.setText(_translate("MainWindow", "开运算"))
        self.Close.setText(_translate("MainWindow", "闭运算"))
        self.text_7.setText(_translate("MainWindow", "边缘检测"))
        self.Roberts.setText(_translate("MainWindow", "Roberts算子"))
        self.Sobel.setText(_translate("MainWindow", "Sobel算子"))
        self.LoG.setText(_translate("MainWindow", "LoG算子"))
        self.Prewitt.setText(_translate("MainWindow", "Prewitt算子"))
        self.Laplacian.setText(_translate("MainWindow", "Laplacian算子"))
        self.Canny.setText(_translate("MainWindow", "Canny算子"))
        self.text_5.setText(_translate("MainWindow", "图像信息"))
        self.Import.setText(_translate("MainWindow", "导入"))
        self.Save.setText(_translate("MainWindow", "保存"))
        self.label_1.setText(_translate("MainWindow", "高度："))
        self.label_2.setText(_translate("MainWindow", "宽度："))
        self.label_3.setText(_translate("MainWindow", "通道数："))
        self.label_4.setText(_translate("MainWindow", "图片类型："))
        self.Label_H.setText(_translate("MainWindow", "0"))
        self.Label_W.setText(_translate("MainWindow", "0"))
        self.Label_T.setText(_translate("MainWindow", "0"))
        self.Label_Type.setText(_translate("MainWindow", "uint8"))
        self.text_3.setText(_translate("MainWindow", " 处理前"))
        self.text_4.setText(_translate("MainWindow", " 处理后"))
        self.text_1.setText(_translate("MainWindow", "基本处理"))
        self.Grayscale.setText(_translate("MainWindow", "灰度处理"))
        self.Binarization.setText(_translate("MainWindow", "二值化处理"))
        self.text_2.setText(_translate("MainWindow", "图像增强"))
        self.Histogram.setText(_translate("MainWindow", "灰度直方图"))
        self.Mean.setText(_translate("MainWindow", "均值滤波"))
        self.LowPass.setText(_translate("MainWindow", "低通滤波"))
        self.Equalize.setText(_translate("MainWindow", "均衡化"))
        self.Median.setText(_translate("MainWindow", "中值滤波"))
        self.HighPass.setText(_translate("MainWindow", "高通滤波"))


# ===================== 图像转换工具函数 =====================
def cvImgtoQtImg(cvImg):
    QtImgBuf = cv2.cvtColor(cvImg, cv2.COLOR_BGR2BGRA)
    QtImg = QImage(QtImgBuf.data, QtImgBuf.shape[1], QtImgBuf.shape[0], QImage.Format_RGB32)
    return QtImg

def QImage2CV(qimg):
    tmp = qimg
    cv_image = np.zeros((tmp.height(), tmp.width(), 3), dtype=np.uint8)
    for row in range(0, tmp.height()):
        for col in range(0, tmp.width()):
            r = qRed(tmp.pixel(col, row))
            g = qGreen(tmp.pixel(col, row))
            b = qBlue(tmp.pixel(col, row))
            cv_image[row, col, 0] = r
            cv_image[row, col, 1] = g
            cv_image[row, col, 2] = b
    cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
    return cv_image

def QPixmap2cv(qtpixmap):
    try:
        qimg = qtpixmap.toImage()
        temp_shape = (qimg.height(), qimg.bytesPerLine() * 8 // qimg.depth())
        temp_shape += (4,)
        ptr = qimg.bits()
        ptr.setsize(qimg.byteCount())
        result = np.array(ptr, dtype=np.uint8).reshape(temp_shape)
        result = result[..., :3]
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    except Exception as e:
        traceback.print_exc()
    return result

def FFT2(img):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    res = 20 * np.log(np.abs(fshift))
    res = res - res.min()
    res = res / res.max() * 255
    res = np.array(res, np.uint8)
    plt.imshow(res)
    plt.axis('off')
    plt.savefig('Img.png', bbox_inches='tight', pad_inches=0.0)
    plt.close()
    result = cv2.imread('Img.png', 0)
    os.remove('Img.png')
    return result


# ===================== 主窗口逻辑类 =====================
class MyWindow(QMainWindow):
    def __init__(self, ui):
        super().__init__()
        self.ui = ui
        self.ui.setupUi(self)
        self.picpath = ''
        self.openfile_name = ''
        self.pixmapBefore = QPixmap()
        self.pixmapAfter = QPixmap()

        self.ui.PicBefore.setScaledContents(False)
        self.ui.PicBefore.setAlignment(Qt.AlignCenter)
        self.ui.PicAfter.setScaledContents(False)
        self.ui.PicAfter.setAlignment(Qt.AlignCenter)

        # 绑定所有图像处理按钮
        self.ui.Import.clicked.connect(lambda: self.Import())
        self.ui.Grayscale.clicked.connect(lambda: self.Grayscale())
        self.ui.Binarization.clicked.connect(lambda: self.Binarization())
        self.ui.Histogram.clicked.connect(lambda: self.Histogram())
        self.ui.Equalize.clicked.connect(lambda: self.Equalize())
        self.ui.Mean.clicked.connect(lambda: self.Mean())
        self.ui.Median.clicked.connect(lambda: self.Median())
        self.ui.LowPass.clicked.connect(lambda: self.Lowpass())
        self.ui.HighPass.clicked.connect(lambda: self.Highpass())
        self.ui.Roberts.clicked.connect(lambda: self.Roberts())
        self.ui.Prewitt.clicked.connect(lambda: self.Prewitt())
        self.ui.Sobel.clicked.connect(lambda: self.Sobel())
        self.ui.Corrosion.clicked.connect(lambda: self.Corrosion())
        self.ui.Expansion.clicked.connect(lambda: self.Expansion())
        self.ui.Open.clicked.connect(lambda: self.Open())
        self.ui.Close.clicked.connect(lambda: self.Close())
        self.ui.LoG.clicked.connect(lambda: self.LOG())
        self.ui.Laplacian.clicked.connect(lambda: self.Laplacian())
        self.ui.Canny.clicked.connect(lambda: self.Canny())
        self.ui.Save.clicked.connect(lambda: self.Save())
        # pushButton_4 深度学习按钮保留但不绑定功能

    def Import(self):
        self.openfile_name = QFileDialog.getOpenFileName(self, '选择文件', '', "Image Files (*.png *.jpg *.bmp)")[0]
        if not self.openfile_name:
            return
        try:
            self.pixmapBefore = QPixmap(self.openfile_name)
            if self.pixmapBefore.isNull():
                raise ValueError("无法加载图片文件")
            self.picpath = self.openfile_name
            cv_path = self.convert_path(self.picpath)
            image = cv2.imdecode(np.fromfile(cv_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("无法读取图片文件")
            self.ui.Label_H.setText(str(image.shape[0]))
            self.ui.Label_W.setText(str(image.shape[1]))
            self.ui.Label_T.setText(str(image.shape[2]))
            self.ui.Label_Type.setText(str(image.dtype))
            self.resizeImage(self.ui.PicBefore, self.pixmapBefore)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "错误", f"加载图片文件时出错: {e}")

    def Save(self):
        if self.pixmapAfter.isNull():
            QMessageBox.about(self, '保存失败', '没有已经处理完成的图片')
            return
        SaveName = QFileDialog.getSaveFileName(self, '选择文件', '', "Image Files (*.png *.jpg *.bmp)")[0]
        if not SaveName:
            return
        try:
            if type(self.pixmapAfter) == QImage:
                result = cv2.imwrite(SaveName, QImage2CV(self.pixmapAfter))
            else:
                result = cv2.imwrite(SaveName, QPixmap2cv(self.pixmapAfter))
            if result:
                QMessageBox.about(self, '保存成功', '保存成功')
            else:
                QMessageBox.about(self, '保存失败', '路径中不能含有中文和空格')
        except Exception as e:
            traceback.print_exc()

    def resizeImage(self, label, pixmap):
        if pixmap:
            label.setPixmap(pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self.resizeImage(self.ui.PicBefore, self.pixmapBefore)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)
        super(MyWindow, self).resizeEvent(event)

    def load_image(self):
        return cv2.imdecode(np.fromfile(self.picpath, dtype=np.uint8), cv2.IMREAD_COLOR)

    def check(self):
        if self.pixmapBefore.isNull():
            QMessageBox.about(self, '操作失败', '请先导入图片')
            return True
        img = self.load_image()
        if img is None:
            QMessageBox.about(self, '操作失败', '无法读取图片')
            return True
        return False

    def Grayscale(self):
        if self.check():
            return
        img = self.load_image()
        grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        qt_img = cvImgtoQtImg(grayImg)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Binarization(self):
        if self.check():
            return
        try:
            img = self.load_image()
            grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            qt_img = cvImgtoQtImg(cv2.threshold(grayImg, 127, 255, cv2.THRESH_BINARY)[1])
            self.pixmapAfter = QPixmap.fromImage(qt_img)
            self.resizeImage(self.ui.PicAfter, self.pixmapAfter)
        except Exception as e:
            traceback.print_exc()

    def Histogram(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 255])
        plt.plot(hist)
        plt.savefig('img.jpg')
        plt.close()
        self.pixmapAfter = QPixmap('img.jpg')
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)
        os.remove('img.jpg')

    def Equalize(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        res = cv2.equalizeHist(gray)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Mean(self):
        if self.check():
            return
        img = self.load_image()
        res = cv2.blur(img, (3, 5))
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Median(self):
        if self.check():
            return
        img = self.load_image()
        res = cv2.medianBlur(img, 5)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Roberts(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        kx = np.array([[-1, 0], [0, 1]], dtype=int)
        ky = np.array([[0, -1], [1, 0]], dtype=int)
        x = cv2.filter2D(binary, cv2.CV_16S, kx)
        y = cv2.filter2D(binary, cv2.CV_16S, ky)
        absX = cv2.convertScaleAbs(x)
        absY = cv2.convertScaleAbs(y)
        res = cv2.addWeighted(absX, 0.5, absY, 0.5, 0)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Prewitt(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        kx = np.array([[1,1,1],[0,0,0],[-1,-1,-1]])
        ky = np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
        x = cv2.filter2D(binary, -1, kx)
        y = cv2.filter2D(binary, -1, ky)
        absX = cv2.convertScaleAbs(x)
        absY = cv2.convertScaleAbs(y)
        res = cv2.addWeighted(absX,0.5,absY,0.5,0)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Sobel(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, binary = cv2.threshold(gray,127,255,cv2.THRESH_BINARY)
        sx = cv2.Sobel(binary,cv2.CV_16S,1,0)
        sy = cv2.Sobel(binary,cv2.CV_16S,0,1)
        absX = cv2.convertScaleAbs(sx)
        absY = cv2.convertScaleAbs(sy)
        res = cv2.addWeighted(absX,0.5,absY,0.5,0)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Lowpass(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        h,w = gray.shape
        ch,cw = h//2,w//2
        mask = np.zeros_like(gray)
        mask[ch-50:ch+50,cw-50:cw+50] = 1
        fshift = fshift * mask
        ifft = np.fft.ifftshift(fshift)
        res = np.fft.ifft2(ifft)
        res = np.abs(res).astype(np.uint8)
        cv2.imwrite("img.jpg",res)
        self.pixmapAfter = QPixmap("img.jpg")
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)
        os.remove("img.jpg")

    def Highpass(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        h,w = gray.shape
        ch,cw = h//2,w//2
        fshift[ch-25:ch+25,cw-25:cw+25] = 0
        ifft = np.fft.ifftshift(fshift)
        res = np.fft.ifft2(ifft)
        res = np.abs(res).astype(np.uint8)
        cv2.imwrite("img.jpg",res)
        self.pixmapAfter = QPixmap("img.jpg")
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)
        os.remove("img.jpg")

    def Corrosion(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        ret,binary = cv2.threshold(gray,55,255,cv2.THRESH_BINARY)
        binary = 255 - binary
        kernel = np.ones((3,3),np.uint8)
        res = cv2.erode(binary,kernel)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Expansion(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        ret,binary = cv2.threshold(gray,55,255,cv2.THRESH_BINARY)
        binary = 255 - binary
        kernel = np.ones((3,3),np.uint8)
        res = cv2.dilate(binary,kernel)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Open(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        ret,binary = cv2.threshold(gray,55,255,cv2.THRESH_BINARY)
        binary = 255 - binary
        kernel = np.ones((3,3),np.uint8)
        res = cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Close(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        ret,binary = cv2.threshold(gray,55,255,cv2.THRESH_BINARY)
        binary = 255 - binary
        kernel = np.ones((3,3),np.uint8)
        res = cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def LOG(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray,(3,3),1)
        log = cv2.Laplacian(blur,cv2.CV_16S,ksize=1)
        res = cv2.convertScaleAbs(log)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Laplacian(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray,cv2.CV_16S,ksize=3)
        res = cv2.convertScaleAbs(lap)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Canny(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray,(7,7),1)
        res = cv2.Canny(blur,50,150)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def convert_path(self,path):
        return path.replace("/", "\\")


# ===================== 程序入口 =====================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = Ui_MainWindow()
    window = MyWindow(ui)
    window.show()
    sys.exit(app.exec_())