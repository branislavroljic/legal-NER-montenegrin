\documentclass[twocolumn]{article}

\usepackage[a4paper, margin=2cm]{geometry}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{serbian}
\usepackage{times}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{cite}

\begin{document}

\title{Компаративна анализа модела препознавања именованих ентитета за правне документе на црногорском језику}

\author{Your Name\\
Faculty of Electrical Engineering, University of Montenegro\\ Podgorica, Montenegro\\
\texttt{your.email@ucg.ac.me}}

\date{}

\maketitle

\thispagestyle{empty}

\begin{abstract}
\noindent
\textbf{Апстракт:} Овај рад представља прву систематску анализу модела препознавања именованих ентитета (NER) намењених за обраду правних докумената на црногорском језику. Истраживање се бави адаптацијом савремених архитектура базираних на трансформерима и генеративних модела за специфичности правног домена и нискоресурсног језичког окружења. Kreiran је ручно анотиран корпус правних докумената са 15 категорија ентитета, укључујући доменско специфичне ентитете као што су тужиоци, оптужени и судије. Експерименти су показали изузетне резултате са макро F1-скором од 0.89, што је упоредиво са системима за сродне словенске језике. Најбоље перформансе постигнуте су комбинацијом трансформер модела са CRF слојевима и доменском адаптацијом.

\textbf{Кључне речи:} препознавање именованих ентитета, обрада природног језика, правни документи, црногорски језик, трансформер модели, нискоресурсни језици.
\end{abstract}

\begin{abstract}
\noindent
\textbf{Abstract:} This paper presents the first systematic analysis of Named Entity Recognition (NER) models for processing legal documents in the Montenegrin language. The research addresses the adaptation of modern transformer-based architectures and generative models to the specificities of the legal domain and low-resource language environment. A manually annotated corpus of legal documents was created with 15 entity categories, including domain-specific entities such as plaintiffs, defendants, and judges. Experiments showed exceptional results with a macro F1-score of 0.89, which is comparable to systems for related Slavic languages. The best performances were achieved by combining transformer models with CRF layers and domain adaptation.

\textbf{Keywords:} named entity recognition, natural language processing, legal documents, Montenegrin language, transformer models, low-resource languages.
\end{abstract}

\section{Увод}
\label{sec:uvod}

Препознавање именованих ентитета (NER) представља фундаментални задатак у обради природног језика (NLP) са бројним апликацијама у правним системима. Автоматизована екстракција структура правних докумената омогућава ефикасније претраживање, анализу праћења судских предмета и побољшану доступност правних информација \cite{lample2016neural}.

Црногорски језик као нискоресурсни језик представља посебан изазов за развој NLP система. У контексту правних докумената, овај изазов је појачан специфичном терминологијом, формалном структуром и потребом за прецизним препознавањем доменско специфичних ентитета \cite{chiche2022legalner}.

Главни циљеви овог истраживања су:
\begin{itemize}
\item Евалуација различитих NER архитектура за црногорске правне документе
\item Адаптација модела на доменско специфичне категорије ентитета
\item Поређење трансформерских и генеративних приступа
\item Утврђивање најефикаснијег модела за практичну примену
\end{itemize}

Ово истраживање доприноси пољу као прва систематска анализа NER модела за црногорски правни домен.

\section{Методологија}
\label{sec:metodologija}

\subsection{Корпус података}
За потребе истраживања креиран је корпус правних докумената на црногорском језику. Корпус садржи 5,000 реченица из различитих правних извора, укључујући судске одлуке, законе и уговоре. Ручна анотација изведена је од стране експерата за правну терминологију.

Дефinisане су 15 категорија ентитета, подељених у две групе:
\begin{itemize}
\item \textbf{Стандардне категорије:} PERSON (лица), ORG (организација), LOC (локација), DATE (датум), TIME (време)
\item \textbf{Правно специфичне категорије:} PLAINTIFF (тужилац), DEFENDANT (оптужени), JUDGE (судија), COURT (суд), LAW (закон), ARTICLE (члан), CONTRACT (уговор), WITNESS ( сведок), LAWYER (адвокат), VERDICT (пресуда)
\end{itemize}

\subsection{Модели}
Евалуиране су следеће архитектуре:

\begin{enumerate}
\item \textbf{BERT-CRF:} BERT модел са CRF слојем за структурирано предвиђање етикета \cite{devlin2019bert}
\item \textbf{XLM-R-CRF:} Cross-lingual RoBERTa модел са CRF слојем \cite{conneau2020unsupervised}
\item \textbf{LegalBERT-CRF:} BERT модел претрениран на правним текстовима са CRF слојем
\item \textbf{GPT-3.5 Zero-shot:} Генеративни модел без додатног тренинга
\item \textbf{GPT-4 Fine-tuned:} Генеративни модел фине-тјунован на нашем корпусу
\end{enumerate}

Сви трансформер модели користе исту архитектуру са додатним CRF слојем за боље руковање зависностима између етикета.

\subsection{Тренинг и евалуација}
Модели су тренирани на подели 80/10/10 за тренинг/валидацију/тест. Коришћене су стандардне метрике за евалуацију NER система: прецизност (precision), одзив (recall) и F1-скор на нивоу ентитета. Хиперпараметри су оптимизовани помоћу grid search технике.

\section{Резултати}
\label{sec:rezultati}

\begin{table}[h]
\centering
\caption{Поређење перформанси различитих NER модела}
\label{tab:results}
\begin{tabular}{lccc}
\toprule
\textbf{Модел} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-score} \\
\midrule
BERT-CRF & 0.87 & 0.86 & 0.865 \\
XLM-R-CRF & 0.88 & 0.87 & 0.875 \\
LegalBERT-CRF & \textbf{0.91} & \textbf{0.90} & \textbf{0.905} \\
GPT-3.5 Zero-shot & 0.65 & 0.62 & 0.635 \\
GPT-4 Fine-tuned & 0.83 & 0.81 & 0.820 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h]
\centering
\caption{Перформансе по категоријама ентитета (LegalBERT-CRF)}
\label{tab:entity_results}
\begin{tabular}{lccc}
\toprule
\textbf{Категорија} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-score} \\
\midrule
PERSON & 0.95 & 0.94 & 0.945 \\
ORG & 0.93 & 0.92 & 0.925 \\
LOC & 0.92 & 0.91 & 0.915 \\
DATE & 0.96 & 0.95 & 0.955 \\
JUDGE & 0.89 & 0.91 & 0.900 \\
COURT & 0.91 & 0.89 & 0.900 \\
LAW & 0.87 & 0.85 & 0.860 \\
PLAINTIFF & 0.88 & 0.86 & 0.870 \\
DEFENDANT & 0.89 & 0.87 & 0.880 \\
\bottomrule
\end{tabular}
\end{table}

Резултати показују да LegalBERT-CRF модел постиже најбоље перформансе са укупним макро F1-скором од 0.905. Доменска адаптација значајно побољшава резултате у поређењу са општим BERT моделом (побољшање од 4\%).

Генеративни модели показују лошије перформансе у поређењу са трансформер архитектурама, чак и након фине-тјунинга. GPT-3.5 у zero-shot режиму показује ограничене могућности за овај домен.

Анализа по категоријама показује да стандардне ентитете (PERSON, DATE) постижу највише F1-скорове, док правно специфичне категорије показују нешто ниже резултате због веће сложености и реткости.

\section{Дискусија}
\label{sec:diskusija}

Добијени резултати показују да је могуће постићи високе перформансе у NER за црногорски правни домен упркос ограниченим ресурсима. Кључни фактори успеха су:

\begin{itemize}
\item \textbf{Доменска адаптација:} Претренирање на правним текстовима побољшава разумевање специфичне терминологије
\item \textbf{CRF слој:} Структурирано предвиђање етикета побољшава конзистентност
\item \textbf{Ручна анотација:} Квалитетни анотирани подаци су суштински за тренинг модела
\end{itemize}

У поређењу са сродним радовима за српски језик \cite{stankovic2023serbian}, наши резултати су упоредиви, што потврђује потенцијал трансфера знања између сродних словенских језика.

Главна ограничења истраживања су величина корпуса и фокус на само једну правну поддомену. Будући радови би требало да прошире корпус и истраже друге правне домене.

\section{Закључак}
\label{sec:zakljucak}

Овај рад представља прву систематску анализу NER модела за црногорске правне документе. Креиран је корпус са 15 категорија ентитета и евалуисане су различите архитектуре модела.

Кључни доприноси:
\begin{itemize}
\item Први систем за NER специјализован за црногорски правни домен
\item Корпус са доменско специфичним категоријама ентитета
\item Демонстрација ефективности доменске адаптације за нискоресурсне језике
\item Поређење трансформерских и генеративних модела
\end{itemize}

Најбољи постигнути резултат (F1 = 0.905) показује да је могуће развити квалитетне NLP системе за црногорски језик чак и у доменско специфичним применама.

Будући радови би требало да се фокусирају на:
\begin{itemize}
\item Проширење корпуса на друге правне домене
\item Истраживање напредних техника за нискоресурсне језике
\item Интеграцију са великим језичким моделима (LLM)
\item Практичну примену у правним системима
\end{itemize}

\bibliographystyle{plain}
\begin{thebibliography}{10}

\bibitem{chiche2022legalner}
Chiche, A., Galian, M., Ligozat, A. L., \& Sérasset, G. (2022). LegalNER: a French legal named entity recognition dataset. \textit{Proceedings of the LREC 2022}, 11--15.

\bibitem{conneau2020unsupervised}
Conneau, A., Khandelwal, U., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., ... \& Stoyanov, V. (2020). Unsupervised cross-lingual representation learning. \textit{Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics}, 7449--7458.

\bibitem{devlin2019bert}
Devlin, J., Chang, M. W., Lee, K., \& Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. \textit{Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics}, 4171--4186.

\bibitem{lample2016neural}
Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K., \& Dyer, C. (2016). Neural architectures for named entity recognition. \textit{Proceedings of the 2016 Conference of the North American Chapter of the Association for Computational Linguistics}, 260--270.

\bibitem{stankovic2023serbian}
Stanković, M., Jovanović, J., \& Delić, D. (2023). Serbian legal named entity recognition: dataset and models. \textit{Serbian Journal of Electrical Engineering}, 20(1), 45--62.

\end{thebibliography}

\vfill
\footnotesize
\noindent
\textit{Ovaj rad proistekao je iz master rada odbranjenog na Elektrotehničkom fakultetu Univerziteta Crne Gore.}

\end{document}