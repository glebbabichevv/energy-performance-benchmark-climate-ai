# References

This document lists key references, research papers, and resources related to the benchmark project.

## Time Series Forecasting Models

### ARIMA

1. Box, G. E. P., & Jenkins, G. M. (1976). *Time Series Analysis: Forecasting and Control*. Holden-Day.

2. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/

### Prophet

3. Taylor, S. J., & Letham, B. (2018). Forecasting at scale. *The American Statistician*, 72(1), 37-45. https://doi.org/10.1080/00031305.2017.1380080

4. Facebook Prophet Documentation. https://facebook.github.io/prophet/

### LSTM

5. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural computation*, 9(8), 1735-1780.

6. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: continual prediction with LSTM. *Neural computation*, 12(10), 2451-2471.

### N-BEATS

7. Oreshkin, B. N., Carpov, D., Chapados, N., & Bengio, Y. (2020). N-BEATS: Neural basis expansion analysis for interpretable time series forecasting. *ICLR 2020*. https://arxiv.org/abs/1905.10437

8. Oreshkin, B. N., et al. (2021). N-BEATS: Neural basis expansion analysis for interpretable time series forecasting. *Journal of Machine Learning Research*, 22, 1-78.

### Temporal Fusion Transformer (TFT)

9. Lim, B., et al. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748-1764. https://arxiv.org/abs/1912.09363

10. Lim, B., & Zohren, S. (2021). Time-series forecasting with deep learning: a survey. *Philosophical Transactions of the Royal Society A*, 379(2194), 20200209.

## Energy-Efficient Machine Learning

11. Strubell, E., Ganesh, A., & McCallum, A. (2019). Energy and policy considerations for deep learning in NLP. *ACL 2019*. https://arxiv.org/abs/1906.02243

12. Schwartz, R., et al. (2020). Green AI. *Communications of the ACM*, 63(12), 54-63.

13. Lacoste, A., et al. (2019). Quantifying the carbon footprint of machine learning. *NeurIPS 2019 Workshop on Climate Change*.

14. Henderson, P., et al. (2020). Towards the systematic reporting of the energy and carbon footprints of machine learning. *Journal of Machine Learning Research*, 21(248), 1-43.

## Climate Forecasting

15. Reichstein, M., et al. (2019). Deep learning and process understanding for data-driven Earth system science. *Nature*, 566(7743), 195-204.

16. Rolnick, D., et al. (2019). Tackling climate change with machine learning. *ACM Computing Surveys*, 55(2), 1-96. https://arxiv.org/abs/1906.05433

17. Ham, Y. G., et al. (2019). Deep learning for multi-year ENSO forecasts. *Nature*, 573(7775), 568-572.

## Benchmarking and Evaluation

18. Montero-Manso, P., et al. (2020). FFORMA: Feature-based forecast model averaging. *International Journal of Forecasting*, 36(1), 86-92.

19. Makridakis, S., et al. (2020). The M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346-1364.

20. Godahewa, R., et al. (2021). Monash time series forecasting repository. *arXiv preprint* arXiv:2105.06643.

## Large Language Models for Forecasting

21. Gruver, N., et al. (2024). Large language models are zero-shot time series forecasters. *NeurIPS 2024*. https://arxiv.org/abs/2310.07820

22. Jin, M., et al. (2024). LLMTime: Zero-shot time series forecasting with pretrained language models. *ICLR 2024*.

23. Chang, C., et al. (2024). A survey on time-series pre-trained models. *arXiv preprint* arXiv:2305.10723.

## Data Sources (Future)

### ИВЦ (Information and Computing Center)

- Official climate data for Kazakhstan
- Historical weather records
- Multiple weather stations
- Contact: [To be added]

### ALSECO (Almaty State Environmental Committee)

- Local climate monitoring data
- Real-time measurements
- Historical archives
- Contact: [To be added]

### Public Climate Data Sources

24. NOAA Climate Data Online. https://www.ncdc.noaa.gov/cdo-web/

25. World Meteorological Organization. https://public.wmo.int/

26. Climate Data Store (Copernicus). https://cds.climate.copernicus.eu/

## Software and Libraries

27. Pandas Development Team. (2020). pandas-dev/pandas: Pandas. Zenodo. https://doi.org/10.5281/zenodo.3509134

28. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS 2019*.

29. Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with python. *9th Python in Science Conference*.

30. Prophet: Forecasting at scale. https://github.com/facebook/prophet

## Methodology and Best Practices

31. Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679-688.

32. Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437-450.

33. Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192-213.

## Energy Measurement

34. Intel Power Gadget. https://software.intel.com/content/www/us/en/develop/tools/power-gadget.html

35. NVIDIA System Management Interface. https://developer.nvidia.com/nvidia-system-management-interface

36. RAPL (Running Average Power Limit). Intel Architecture.

## Related Benchmarks

37. Monash Time Series Forecasting Repository. https://forecastingdata.org/

38. M-Competitions. https://www.mcompetitions.unic.ac.cy/

39. Time Series Forecasting Competitions. https://www.kaggle.com/competitions?search=time+series

## Open Source Projects

40. PyTorch Forecasting. https://github.com/jdb78/pytorch-forecasting

41. NeuralForecast. https://github.com/Nixtla/neuralforecast

42. Darts. https://github.com/unit8co/darts

## Citation

If you use this benchmark in your research, please cite:

```bibtex
@software{babichev2024climate,
  author = {Babichev, Gleb},
  title = {Energy \& Performance Benchmark of AI Models for Climate Forecasting},
  version = {1.0.0},
  date = {2024-11-23},
  url = {https://github.com/gleb-babichev/climate-forecasting-benchmark},
  doi = {10.0000/placeholder}
}
```

---

*This list will be updated as the project evolves and new references are added.*

