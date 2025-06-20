from abc import abstractmethod
from dataclasses import dataclass, field

import numpy as np
import matplotlib.pyplot as plt

from .plot_style import MyCycler, reset_property_cycler


class DataLine:
    x: np.ndarray
    y: np.ndarray

    def scale_x(self, value: float) -> np.ndarray:
        self.x *= value
        
        return self.x
    
    def scale_y(self, value: float) -> np.ndarray:
        self.y *= value

        return self.y


@dataclass
class SingleLine(DataLine):
    x: list[float]
    y: list[float]
    label: str
    marker: None = ""  # Set to None to create with marker
    linestyle: None = None  # Set to "" to remove line

    def __post_init__(self):
        self.x = np.array(self.x)
        self.y = np.array(self.y)



@dataclass
class ContourLine(DataLine):
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    label: str
    fill: bool = False
    color: str = None
    levels: list = None
    inline_label: bool = False
    linestyles: str = None

    def __post_init__(self):
        self.X_grid, self.Y_grid = np.meshgrid(self.x, self.y)

    @property
    def args(self):
        return {
            "levels": self.levels,
            "linestyles": self.linestyles,
            # "colors": self.color
        }

    def scale_x(self, value: float) -> np.ndarray:
        self.x *= value
        self.X_grid *= value
        
        return self.x
    
    def scale_y(self, value: float) -> np.ndarray:
        self.y *= value
        self.Y_grid *= value

        return self.y
        

@dataclass
class Axis:
    min: float
    max: float
    step: float
    label: str
    scale: float = None
    normalise: float = None

    @property
    def ticks(self):
        if None in [self.min, self.max, self.step]:
            return None
        return np.arange(self.min, self.max + self.step, self.step)

    @classmethod
    def none(cls):
        return cls(None, None, None, None)

class GeneralFigure:
    data: list[DataLine]
    x_axis: Axis
    y_axis: Axis

    def __post_init__(self):
        self._create_figure_and_axis()
        self._scale_data()
        self._normalise_data()
        self._plot_data()
        self._format_axis_ticks()
        self._format_axis_labels()
        self._format_legend()
        self.fig.tight_layout()
        
    def _create_figure_and_axis(self):
        self.fig = plt.figure()
        self.ax1 = self.fig.add_subplot(111)
        self.ax = [self.ax1]
        return self.fig, self.ax

    @abstractmethod
    def _plot_data(self):
        ...

    @abstractmethod
    def _format_legend(self):
        ...

    def _create_figure_and_axis(self):
        self.fig = plt.figure()
        self.ax1 = self.fig.add_subplot(111)
        self.ax = [self.ax1]
        return self.fig, self.ax

    def _format_axis_labels(self):
        self.ax1.set_xlabel(self.x_axis.label)
        self.ax1.set_ylabel(self.y_axis.label)

    def _format_axis_ticks(self):
        if self.x_axis.ticks is not None:
            self.ax1.set_xlim((self.x_axis.ticks[0], self.x_axis.ticks[-1]))
            self.ax1.set_xticks(self.x_axis.ticks)
        if self.y_axis.ticks is not None:
            self.ax1.set_ylim((self.y_axis.ticks[0], self.y_axis.ticks[-1]))
            self.ax1.set_yticks(self.y_axis.ticks)
        self.ax1.grid()

    def _scale_data(self):
        # Scale x_data and y_data based on axis scale attributes
        if self.x_axis.scale is not None:
            for line in self.data:
                line.scale_x(self.x_axis.scale)

        if self.y_axis.scale is not None:
            for line in self.data:
                line.scale_y(self.y_axis.scale)

    def _normalise_data(self):
        if self.x_axis.normalise is not None:
            value = self._normalising_value_x()
            for line in self.data:
                line.scale_x(value)

        if self.y_axis.normalise is not None:
            value = self._normalising_value_y()
            for line in self.data:
                line.scale_y(value)

    def _normalising_value_y(self):
        if self.y_axis.normalise is True:
            return 1 / self.data[0].y[0]
        return self.y_axis.normalise
    
    def _normalising_value_x(self):
        if self.x_axis.normalise is True:
            return 1 / self.data[0].x[0]
        return self.x_axis.normalise

    def show(self):
        plt.show()


@dataclass
class SingleFigure(GeneralFigure):
    data: list[SingleLine]
    x_axis: Axis
    y_axis: Axis

    def _plot_data(self):
        self.plots = [
            self.ax1.plot(
                line.x,
                line.y,
                label=line.label,
                marker=line.marker,
                linestyle=line.linestyle,
            )[0]
            for line in self.data
        ]
        return self.plots

    def add_data(self, data: list[SingleLine], reset_cycler: bool = True):
        """Method to add aditional data lines to the existing plot. This is
        mostly used to compare multiple data sources, where one data source is
        represented with the lines, whereas the other is preseneted with the
        markers. For this the option to reset the property cycler is used to
        have a clear comparison.

        Args:
            data (list[Line]): List of data lines
            reset_cycler (bool): Boolean which indicicates whether the
            property cycler is to be reset. Defaults to true.
        """
        if reset_cycler:
            reset_property_cycler()
        for line in data:
            self.plots.append(
                self.ax1.plot(
                    line.x,
                    line.y,
                    label=line.label,
                    marker=line.marker,
                    linestyle=line.linestyle,
                )[0]
            )

    def _create_legend(self, lables: list[str]):
        """Method to create a legend of markers and lines for the given labels.

        This is mosltu used when data is compared, where on e data line is
        represented by the lines, while the other data source is presented with
        the markers. This way the legend can combine both data lines.

        Args:
            lables (list[str]): List with names for the labels.
        """
        reset_property_cycler()
        plots = [
            self.ax1.plot(list(), list(), marker=None, label=label)[0]
            for label in lables
        ]
        labs = [l.get_label() for l in plots]
        self.ax1.legend(plots, labs)

    def _format_legend(self):
        labs = [l.get_label() for l in self.plots]
        self.ax1.legend(self.plots, labs, loc=0)


@dataclass
class ContourFig(GeneralFigure):
    data: list[ContourLine]
    x_axis: Axis
    y_axis: Axis

    def __post_init__(self):
        super().__post_init__()
        self._add_inline_labels()
        return 

    def _add_inline_labels(self):
        for line, plot in zip(self.data, self.plots):
            if line.inline_label:
                self.ax[0].clabel(plot, inline=True)
    
    @property
    def plotting_functions(self):
        return [
            self.ax1.contourf if line.fill else self.ax1.contour
            for line in self.data
        ]   

    def _plot_data(self):
        self.plots = [
            func(
                line.X_grid,
                line.Y_grid,
                line.z,
                colors=line.color if line.color is not None else color,
                **line.args
            )
            for func, line, color in zip(self.plotting_functions, self.data, MyCycler().colors)
        ]

        return self.plots


@dataclass
class TwinXFigure(GeneralFigure):
    data: list[list[SingleLine]]
    x_label: str
    y_labels: list[str]
    x_ticks: list[float] = None
    y_ticks: list[list[float]] = None

    def _create_figure_and_axis(self):
        self.fig = plt.figure()
        self.ax1 = self.fig.add_subplot(111)
        self.ax2 = self.ax1.twinx()
        self.ax2._get_lines.prop_cycler = self.ax1._get_lines.prop_cycler
        self.ax = [self.ax1, self.ax2]
        return self.fig, self.ax

    def _plot_data(self):
        self.plots = [
            ax.plot(line.x, line.y, label=line.label, marker=line.marker)[0]
            for ax, ax_data in zip(self.ax, self.data)
            for line in ax_data
        ]

    def _format_axis_labels(self):
        self.ax1.set_xlabel(self.x_label)
        for ax, label in zip(self.ax, self.y_labels):
            ax.set_ylabel(label)
        self.fig.tight_layout()

    def _format_legend(self):
        labs = [l.get_label() for l in self.plots]
        self.ax1.legend(self.plots, labs, loc=0)

    def _format_axis_ticks(self):
        if self.x_ticks is not None:
            self.ax1.set_xlim((self.x_ticks[0], self.x_ticks[-1]))
            self.ax1.set_xticks(self.x_ticks)
        if self.y_ticks is not None:
            for ax, y_ticks in zip(self.ax, self.y_ticks):
                if y_ticks is not None:
                    ax.set_ylim((y_ticks[0], y_ticks[-1]))
                    ax.set_yticks(y_ticks)
        self.ax1.grid()


def main():
    pass


if __name__ == "__main__":
    main()


# End
