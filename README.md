<p align="center">
  <img src="assets/weathergenerator_logo.png" alt="WeatherGenerator" width="400px">
</p>

<div align="center">
  <h1>The WeatherGenerator <br> Machine Learning Earth System Model</h1>
</div>

The WeatherGenerator project is developing a machine learning-based Earth system model. 
It will be trained on a wide range of datasets, including reanalyses, forecast data and observations, to provide a robust and versatile model for the dynamics.
Through this, it can be used for a wide-range of applications. General updates are shared on the project website: [weathergenerator.eu](https://weathergenerator.eu/) 

More details coming soon. Please open an issue if you are interested in using the model.

<hr>

<p align="center">
  <img src="assets/weathergenerator_partner.png" alt="Partners" width="1000px">
</p>

# How to use the WeatherGenerator project

The model is currently being developed by the WeatherGenerator Consortium. If you want to
engage, you are encouraged to contact us first by opening an issue on Github.

# HEALPix cell picker website

The standalone [HEALPix cell picker](packages/latent_decoder/README.md#pick-cells-interactively)
can run on Render without installing the model training stack or accessing hindcast data.

1. Commit and push the picker package and [render.yaml](render.yaml) to a repository
  and branch you can connect to Render (a fork is fine).
2. In [Render](https://dashboard.render.com/), choose **New → Blueprint**, connect
  that repository, and select the branch containing the picker. Leave the Blueprint
  path at its default, `render.yaml`.
3. Review the **Free** Python service and deploy. Open the HTTPS URL shown by Render
  once the deployment is healthy.

The Blueprint uses Gunicorn, binds to Render's assigned port, and installs only the
picker dependencies. Visitor selections stay in their own browser sessions. Free
services can sleep when idle; see the [deployment notes](packages/latent_decoder/README.md#publish-the-picker-on-render)
for details and a production smoke test.

# Development guidelines

The [main branch](https://github.com/ecmwf/WeatherGenerator/tree/main) is the most stable version. If you are running experiments, you should use this branch.

The [develop branch](https://github.com/ecmwf/WeatherGenerator/tree/develop) has the latest
features. However, it is currently evolving at a fast pace. It should not be expected to have stable code or weight interfaces, or to be backward compatible.

# Copyright and License

This software is licensed under the terms of the Apache Licence Version 2.0 which can be obtained at [http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0).

In applying this licence, ECMWF does not waive the privileges and immunities granted to it by virtue of its status as an intergovernmental organisation nor does it submit to any jurisdiction.
