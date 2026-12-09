"""The sources cited by the report (writeup.py).

Bibliographic details were checked on 2026-11-29 against Crossref (DOIs), arXiv, the PMLR, JMLR and NeurIPS
proceedings pages, and the ISIC challenge web pages. The three ISIC 2019 data papers are the ones the ISIC data page
asks users of the training set to cite. Page numbers are left out where the publisher's page does not give them.
The sources of the lesion gate were checked on 2026-12-07 against Crossref, arXiv, DataCite and the NeurIPS pages.
"""
from __future__ import annotations

REFERENCES = {
    # data
    "ham10000": 'P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of multi-source '
                'dermatoscopic images of common pigmented skin lesions," *Scientific Data* 5, 180161, 2018. '
                "https://doi.org/10.1038/sdata.2018.161",
    "isbi2017": 'N. C. F. Codella, D. Gutman, M. E. Celebi, B. Helba, M. A. Marchetti, S. W. Dusza, A. Kalloo, '
                'K. Liopyris, N. Mishra, H. Kittler and A. Halpern, "Skin lesion analysis toward melanoma detection: A '
                'challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), hosted by the International '
                'Skin Imaging Collaboration (ISIC)," in *Proc. IEEE 15th International Symposium on Biomedical Imaging*, '
                "pp. 168–172, 2018. https://doi.org/10.1109/ISBI.2018.8363547",
    "bcn20000": 'C. Hernández-Pérez, M. Combalia, S. Podlipnik, N. C. F. Codella, V. Rotemberg, A. C. Halpern, '
                'O. Reiter, C. Carrera, A. Barreiro, B. Helba, S. Puig, V. Vilaplana and J. Malvehy, "BCN20000: '
                'Dermoscopic lesions in the wild," *Scientific Data* 11, 641, 2024. '
                "https://doi.org/10.1038/s41597-024-03387-w",
    "isic2019": "International Skin Imaging Collaboration, ISIC 2019 challenge web page (diagnostic categories). "
                "https://challenge.isic-archive.com/landing/2019/ (accessed 29 November 2026).",
    "padufes20": 'A. G. C. Pacheco, G. R. Lima, A. S. Salomão, B. Krohling, I. P. Biral, G. G. de Angelo, F. C. R. '
                 'Alves Jr, J. G. M. Esgario, A. C. Simora, P. B. C. Castro, F. B. Rodrigues, P. H. L. Frasson, R. A. '
                 'Krohling, H. Knidel, M. C. S. Santos, R. B. do Espírito Santo, T. L. S. G. Macedo, T. R. P. Canuto and '
                 'L. F. S. de Barros, "PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images '
                 'collected from smartphones," *Data in Brief* 32, 106221, 2020. '
                 "https://doi.org/10.1016/j.dib.2020.106221",
    # model and training
    "efficientnet": 'M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," '
                    "in *Proc. 36th International Conference on Machine Learning*, PMLR 97, pp. 6105–6114, 2019. "
                    "https://proceedings.mlr.press/v97/tan19a.html",
    "resnet": 'K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE '
              "Conference on Computer Vision and Pattern Recognition*, pp. 770–778, 2016. "
              "https://doi.org/10.1109/CVPR.2016.90",
    "imagenet": 'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei, "ImageNet: A large-scale hierarchical '
                'image database," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition*, pp. 248–255, '
                "2009. https://doi.org/10.1109/CVPR.2009.5206848",
    "pytorch": 'A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, '
               'L. Antiga, A. Desmaison, A. Köpf, E. Yang, Z. DeVito, M. Raison, A. Tejani, S. Chilamkurthy, B. Steiner, '
               'L. Fang, J. Bai and S. Chintala, "PyTorch: An imperative style, high-performance deep learning library," '
               "in *Advances in Neural Information Processing Systems* 32, 2019. "
               "https://proceedings.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html",
    "adamw": 'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *International Conference on '
             "Learning Representations*, 2019. https://arxiv.org/abs/1711.05101",
    "sgdr": 'I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," in *International '
            "Conference on Learning Representations*, 2017. https://arxiv.org/abs/1608.03983",
    "amp": 'P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, '
           'O. Kuchaiev, G. Venkatesh and H. Wu, "Mixed precision training," in *International Conference on Learning '
           "Representations*, 2018. https://arxiv.org/abs/1710.03740",
    # domain adaptation
    "grl": 'Y. Ganin and V. Lempitsky, "Unsupervised domain adaptation by backpropagation," in *Proc. 32nd '
           "International Conference on Machine Learning*, PMLR 37, pp. 1180–1189, 2015. "
           "https://proceedings.mlr.press/v37/ganin15.html",
    "dann": 'Y. Ganin, E. Ustinova, H. Ajakan, P. Germain, H. Larochelle, F. Laviolette, M. Marchand and '
            'V. Lempitsky, "Domain-adversarial training of neural networks," *Journal of Machine Learning Research* '
            "17(59), pp. 1–35, 2016. https://jmlr.org/papers/v17/15-239.html",
    "invariant_limits": 'H. Zhao, R. Tachet des Combes, K. Zhang and G. J. Gordon, "On learning invariant '
                        'representations for domain adaptation," in *Proc. 36th International Conference on Machine '
                        "Learning*, PMLR 97, pp. 7523–7532, 2019. https://proceedings.mlr.press/v97/zhao19a.html",
    "cdan": 'M. Long, Z. Cao, J. Wang and M. I. Jordan, "Conditional adversarial domain adaptation," in *Advances in '
            "Neural Information Processing Systems* 31, 2018. "
            "https://proceedings.neurips.cc/paper_files/paper/2018/hash/ab88b15733f543179858600245108dd8-Abstract.html",
    "label_shift": 'R. Tachet des Combes, H. Zhao, Y.-X. Wang and G. J. Gordon, "Domain adaptation with conditional '
                   'distribution matching and generalized label shift," in *Advances in Neural Information Processing '
                   "Systems* 33, pp. 19276–19289, 2020. "
                   "https://proceedings.neurips.cc/paper_files/paper/2020/hash/dfbfa7ddcfffeb581f50edcf9a0204bb-"
                   "Abstract.html",
    # evaluation and analysis
    "cluster_bootstrap": 'C. A. Field and A. H. Welsh, "Bootstrapping clustered data," *Journal of the Royal '
                         'Statistical Society: Series B (Statistical Methodology)* 69(3), pp. 369–390, 2007. '
                         "https://doi.org/10.1111/j.1467-9868.2007.00593.x",
    "gradcam": 'R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra, "Grad-CAM: Visual '
               'explanations from deep networks via gradient-based localization," in *Proc. IEEE International '
               "Conference on Computer Vision*, pp. 618–626, 2017. https://doi.org/10.1109/ICCV.2017.74",
    "cam": 'B. Zhou, A. Khosla, A. Lapedriza, A. Oliva and A. Torralba, "Learning deep features for discriminative '
           'localization," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition*, pp. 2921–2929, 2016. '
           "https://doi.org/10.1109/CVPR.2016.319",
    "tsne": 'L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," *Journal of Machine Learning Research* '
            "9(86), pp. 2579–2605, 2008. https://jmlr.org/papers/v9/vandermaaten08a.html",
    "a_distance": 'S. Ben-David, J. Blitzer, K. Crammer and F. Pereira, "Analysis of representations for domain '
                  'adaptation," in *Advances in Neural Information Processing Systems* 19, 2006. '
                  "https://papers.nips.cc/paper_files/paper/2006/hash/b1b0432ceafb0ce714426e9114852ac7-Abstract.html",
    # lesion gate of the app
    "mobilenetv3": 'A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, '
                   'V. Vasudevan, Q. V. Le and H. Adam, "Searching for MobileNetV3," in *Proc. IEEE/CVF International '
                   "Conference on Computer Vision*, pp. 1314–1324, 2019. https://doi.org/10.1109/ICCV.2019.00140",
    "milk10k": "MILK study team, *MILK10k*, ISIC Archive, 2025 (CC BY-NC 4.0). https://doi.org/10.34970/648456",
    "coco": 'T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár and C. L. Zitnick, '
            '"Microsoft COCO: Common objects in context," in *Computer Vision – ECCV 2014*, pp. 740–755, 2014. '
            "https://doi.org/10.1007/978-3-319-10602-1_48",
    "hands11k": 'M. Afifi, "11K Hands: Gender recognition and biometric identification using a large dataset of hand '
                'images," *Multimedia Tools and Applications* 78, pp. 20835–20854, 2019. '
                "https://doi.org/10.1007/s11042-019-7424-8",
    "fairface": 'K. Kärkkäinen and J. Joo, "FairFace: Face attribute dataset for balanced race, gender, and age for '
                'bias measurement and mitigation," in *Proc. IEEE Winter Conference on Applications of Computer '
                'Vision*, pp. 1547–1557, 2021. https://doi.org/10.1109/WACV48630.2021.00159',
    "energy": 'W. Liu, X. Wang, J. Owens and Y. Li, "Energy-based out-of-distribution detection," in *Advances in '
              "Neural Information Processing Systems* 33, 2020. "
              "https://proceedings.neurips.cc/paper_files/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html",
    # related work and image-processing background of the course report (ceng471/); checked on 2026-12-08 against
    # Crossref, OpenAlex, arXiv, Europe PMC and Open Library
    "esteva": 'A. Esteva, B. Kuprel, R. A. Novoa, J. Ko, S. M. Swetter, H. M. Blau and S. Thrun, "Dermatologist-level '
              'classification of skin cancer with deep neural networks," *Nature* 542(7639), pp. 115–118, 2017. '
              "https://doi.org/10.1038/nature21056",
    "gessert": 'N. Gessert, M. Nielsen, M. Shaikh, R. Werner and A. Schlaefer, "Skin lesion classification using '
               'ensembles of multi-resolution EfficientNets with meta data," *MethodsX* 7, 100864, 2020. '
               "https://doi.org/10.1016/j.mex.2020.100864",
    "combalia": 'M. Combalia, N. Codella, V. Rotemberg, C. Carrera, S. Dusza, D. Gutman, B. Helba, H. Kittler, '
                'N. R. Kurtansky, K. Liopyris, M. A. Marchetti, S. Podlipnik, S. Puig, C. Rinner, P. Tschandl, '
                'J. Weber, A. Halpern and J. Malvehy, "Validation of artificial intelligence prediction models for skin '
                'cancer diagnosis using dermoscopy images: the 2019 International Skin Imaging Collaboration Grand '
                'Challenge," *The Lancet Digital Health* 4(5), pp. e330–e339, 2022. '
                "https://doi.org/10.1016/S2589-7500(22)00021-8",
    "pacheco_meta": 'A. G. C. Pacheco and R. A. Krohling, "The impact of patient clinical information on automated skin '
                    'cancer detection," *Computers in Biology and Medicine* 116, 103545, 2019. '
                    "https://doi.org/10.1016/j.compbiomed.2019.103545",
    "daneshjou": 'R. Daneshjou, K. Vodrahalli, R. A. Novoa, M. Jenkins, W. Liang, V. Rotemberg, J. Ko, S. M. Swetter, '
                 'E. E. Bailey, O. Gevaert, P. Mukherjee, M. Phung, K. Yekrang, B. Fong, R. Sahasrabudhe, J. A. C. '
                 'Allerup, U. Okata-Karigane, J. Zou and A. S. Chiou, "Disparities in dermatology AI performance on a '
                 'diverse, curated clinical image set," *Science Advances* 8(32), eabq6147, 2022. '
                 "https://doi.org/10.1126/sciadv.abq6147",
    "freeman": 'K. Freeman, J. Dinnes, N. Chuchu, Y. Takwoingi, S. E. Bayliss, R. N. Matin, A. Jain, F. M. Walter, '
               'H. C. Williams and J. J. Deeks, "Algorithm based smartphone apps to assess risk of skin cancer in '
               'adults: systematic review of diagnostic accuracy studies," *BMJ* 368, m127, 2020. '
               "https://doi.org/10.1136/bmj.m127",
    "hendrycks": 'D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and '
                 'perturbations," in *International Conference on Learning Representations*, 2019. '
                 "https://arxiv.org/abs/1903.12261",
    "domainbed": 'I. Gulrajani and D. Lopez-Paz, "In search of lost domain generalization," arXiv:2007.01434, 2020. '
                 "https://arxiv.org/abs/2007.01434",
    "lpft": 'A. Kumar, A. Raghunathan, R. Jones, T. Ma and P. Liang, "Fine-tuning can distort pretrained features and '
            'underperform out-of-distribution," in *International Conference on Learning Representations*, 2022. '
            "https://arxiv.org/abs/2202.10054",
    "keys": 'R. Keys, "Cubic convolution interpolation for digital image processing," *IEEE Transactions on Acoustics, '
            'Speech, and Signal Processing* 29(6), pp. 1153–1160, 1981. https://doi.org/10.1109/TASSP.1981.1163711',
    "jpeg": 'G. K. Wallace, "The JPEG still picture compression standard," *IEEE Transactions on Consumer Electronics* '
            "38(1), pp. xviii–xxxiv, 1992. https://doi.org/10.1109/30.125072",
    "gonzalez": "R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2017. "
                "ISBN 978-0-13-335672-4.",
}


class Citations:
    """Numbers the references in the order in which the report first cites them."""

    def __init__(self):
        self.used: list[str] = []

    def __call__(self, *keys: str) -> str:
        """The in-text citation, e.g. "[1, 2, 5]"."""
        for key in keys:
            if key not in REFERENCES:
                raise KeyError(f"unknown reference '{key}'")
            if key not in self.used:
                self.used.append(key)
        return "[" + ", ".join(str(n) for n in sorted(self.used.index(k) + 1 for k in keys)) + "]"

    def section(self) -> list[str]:
        md = ["## References", ""]
        for number, key in enumerate(self.used, 1):
            md += [f"[{number}] {REFERENCES[key]}", ""]
        return md
