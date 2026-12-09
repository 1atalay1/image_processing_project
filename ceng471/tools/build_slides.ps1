# Draws the course presentation with PowerPoint (COM) from the JSON description written by slides.py.
# Run through:  py ceng471/tools/slides.py        (Windows with Microsoft PowerPoint and Excel)
param(
    [Parameter(Mandatory = $true)][string]$Spec,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Preview = ""
)
$ErrorActionPreference = "Stop"
$deck = Get-Content -Raw -Encoding UTF8 -Path $Spec | ConvertFrom-Json

$themeIndex = @{ dk1 = 1; lt1 = 2; dk2 = 3; lt2 = 4; accent1 = 5; accent2 = 6; accent3 = 7; accent4 = 8; accent5 = 9; accent6 = 10 }
$alignment = @{ left = 1; center = 2; right = 3 }

function ConvertTo-Bgr([string]$hex) {
    $r = [Convert]::ToInt32($hex.Substring(0, 2), 16)
    $g = [Convert]::ToInt32($hex.Substring(2, 2), 16)
    $b = [Convert]::ToInt32($hex.Substring(4, 2), 16)
    return $r + 256 * $g + 65536 * $b
}

function Set-ThemeColor($colorFormat, [string]$name) { $colorFormat.ObjectThemeColor = $themeIndex[$name] }

# text with small markup: **bold**, ~subscript~ and ^superscript^
function Set-RichText($range, [string]$text) {
    $clean = New-Object System.Text.StringBuilder
    $open = @{}
    $spans = New-Object System.Collections.ArrayList
    $i = 0
    while ($i -lt $text.Length) {
        $kind = ""
        $step = 1
        if ($text[$i] -eq '*' -and $i + 1 -lt $text.Length -and $text[$i + 1] -eq '*') { $kind = "bold"; $step = 2 }
        elseif ($text[$i] -eq '~') { $kind = "sub" }
        elseif ($text[$i] -eq '^') { $kind = "super" }
        if (-not $kind) { [void]$clean.Append($text[$i]) }
        elseif ($open.ContainsKey($kind)) {
            [void]$spans.Add(@($open[$kind], ($clean.Length - $open[$kind]), $kind))
            $open.Remove($kind)
        }
        else { $open[$kind] = $clean.Length }
        $i += $step
    }
    $range.Text = $clean.ToString()
    foreach ($span in $spans) {
        if ($span[1] -le 0) { continue }
        $font = $range.Characters($span[0] + 1, $span[1]).Font
        if ($span[2] -eq "bold") { $font.Bold = -1 }
        elseif ($span[2] -eq "sub") { $font.Subscript = -1 }
        else { $font.Superscript = -1 }
    }
    $range.LanguageID = 1033
}

function Set-TextStyle($range, $e) {
    $range.Font.Size = $e.size
    Set-ThemeColor $range.Font.Color $e.color
    if ($e.bold) { $range.Font.Bold = -1 }
    if ($e.italic) { $range.Font.Italic = -1 }
    if ($e.font -eq "head") { $range.Font.Name = "+mj-lt" }
    if ($e.font -eq "code") { $range.Font.Name = "Consolas" }
    $range.ParagraphFormat.Alignment = $alignment[$e.align]
    $range.ParagraphFormat.SpaceAfter = $e.space
}

function Add-Text($slide, $e) {
    $shape = $slide.Shapes.AddTextbox(1, $e.x, $e.y, $e.w, $e.h)
    $frame = $shape.TextFrame
    $frame.WordWrap = -1
    $frame.AutoSize = 0
    $frame.MarginLeft = 0; $frame.MarginRight = 0; $frame.MarginTop = 0; $frame.MarginBottom = 0
    Set-RichText $frame.TextRange (@($e.text) -join "`r")
    Set-TextStyle $frame.TextRange $e
    if ($e.bullets) {
        $frame.TextRange.ParagraphFormat.Bullet.Visible = -1
        $frame.TextRange.ParagraphFormat.Bullet.Character = 8226
        $frame.Ruler.Levels.Item(1).FirstMargin = 0
        $frame.Ruler.Levels.Item(1).LeftMargin = [int]($e.size * 1.1)
    }
    if ($e.anchor -eq "middle") { $frame.VerticalAnchor = 3 } else { $frame.VerticalAnchor = 1 }
}

function Add-Box($slide, $e) {
    $types = @{ rect = 1; round = 5; oval = 9 }
    $shape = $slide.Shapes.AddShape($types[$e.shape], $e.x, $e.y, $e.w, $e.h)
    $shape.Shadow.Visible = 0
    if ($e.shape -eq "round") { $shape.Adjustments.Item(1) = [Math]::Min(0.5, 9.0 / [Math]::Min($e.w, $e.h)) }
    if ($e.fill) { $shape.Fill.Solid(); Set-ThemeColor $shape.Fill.ForeColor $e.fill } else { $shape.Fill.Visible = 0 }
    if ($e.line) { $shape.Line.Visible = -1; Set-ThemeColor $shape.Line.ForeColor $e.line; $shape.Line.Weight = 1.5 }
    else { $shape.Line.Visible = 0 }
    $frame = $shape.TextFrame
    $frame.WordWrap = -1
    $frame.AutoSize = 0
    $frame.MarginLeft = 9; $frame.MarginRight = 9; $frame.MarginTop = 5; $frame.MarginBottom = 5
    if (@($e.text) -join "") {
        Set-RichText $frame.TextRange (@($e.text) -join "`r")
        Set-TextStyle $frame.TextRange $e
    }
    if ($e.anchor -eq "top") { $frame.VerticalAnchor = 1 } else { $frame.VerticalAnchor = 3 }
}

function Add-Arrow($slide, $e) {
    $line = $slide.Shapes.AddConnector(1, $e.x1, $e.y1, $e.x2, $e.y2)
    $line.Line.EndArrowheadStyle = 2
    $line.Line.Weight = 1.75
    Set-ThemeColor $line.Line.ForeColor $e.color
}

function Add-Image($slide, $e) {
    $picture = $slide.Shapes.AddPicture($e.path, 0, -1, $e.x, $e.y, $e.w, $e.h)
    $picture.AlternativeText = $e.alt
}

function Add-Table($slide, $e) {
    $rows = @($e.rows)
    $nr = $rows.Count
    $nc = @($rows[0]).Count
    $shape = $slide.Shapes.AddTable($nr, $nc, $e.x, $e.y, $e.w, $nr * $e.rowh)
    $table = $shape.Table
    $table.ApplyStyle("{2D5ABB26-0587-4C30-8999-92F81FD0307C}")
    for ($c = 1; $c -le $nc; $c++) { $table.Columns.Item($c).Width = $e.w * $e.widths[$c - 1] }
    for ($r = 1; $r -le $nr; $r++) {
        for ($c = 1; $c -le $nc; $c++) {
            $cell = $table.Cell($r, $c).Shape
            $frame = $cell.TextFrame
            Set-RichText $frame.TextRange ([string]$rows[$r - 1][$c - 1])
            $frame.TextRange.Font.Size = $e.size
            $frame.MarginLeft = 7; $frame.MarginRight = 7; $frame.MarginTop = 3; $frame.MarginBottom = 3
            $frame.VerticalAnchor = 3
            if ($r -eq 1) {
                $cell.Fill.Solid(); Set-ThemeColor $cell.Fill.ForeColor "accent1"
                Set-ThemeColor $frame.TextRange.Font.Color "lt1"; $frame.TextRange.Font.Bold = -1
            }
            else {
                Set-ThemeColor $frame.TextRange.Font.Color "dk1"
                if (($r % 2) -eq 1) { $cell.Fill.Solid(); Set-ThemeColor $cell.Fill.ForeColor "lt2" }
            }
        }
    }
}

function Add-Chart($slide, $e) {
    $types = @{ column = 51; bar = 57 }
    $shape = $slide.Shapes.AddChart2(-1, $types[$e.chart], $e.x, $e.y, $e.w, $e.h)
    $shape.AlternativeText = $e.alt
    $chart = $shape.Chart
    # the chart's workbook (Excel) can take a moment to open
    $book = $null
    for ($attempt = 0; $attempt -lt 40 -and $null -eq $book; $attempt++) {
        $chart.ChartData.Activate()
        $book = $chart.ChartData.Workbook
        if ($null -eq $book) { Start-Sleep -Milliseconds 250 }
    }
    $sheet = $book.Worksheets.Item(1)
    $sheet.Cells.ClearContents() | Out-Null
    $categories = @($e.categories)
    $series = @($e.series)
    for ($j = 0; $j -lt $series.Count; $j++) { $sheet.Cells.Item(1, $j + 2).Value2 = [string]$series[$j].name }
    for ($i = 0; $i -lt $categories.Count; $i++) {
        $sheet.Cells.Item($i + 2, 1).Value2 = [string]$categories[$i]
        for ($j = 0; $j -lt $series.Count; $j++) { $sheet.Cells.Item($i + 2, $j + 2).Value2 = [double]$series[$j].values[$i] }
    }
    $last = [string][char](65 + $series.Count)
    $source = "='{0}'!`$A`$1:`${1}`${2}" -f $sheet.Name, $last, ($categories.Count + 1)
    $chart.SetSourceData($source, 2)
    $book.Close()
    $chart.HasTitle = $false
    $chart.ChartArea.Format.TextFrame2.TextRange.Font.Size = $e.size
    $chart.ChartArea.Format.Fill.Visible = 0
    $chart.ChartArea.Format.Line.Visible = 0
    $chart.HasLegend = [bool]$e.legend
    if ($e.legend) { $chart.Legend.Position = -4160 }
    for ($j = 1; $j -le $series.Count; $j++) {
        $one = $chart.SeriesCollection($j)
        $one.Format.Fill.Solid()
        Set-ThemeColor $one.Format.Fill.ForeColor $series[$j - 1].color
        # ready-made label strings: number formats would follow the regional settings of the computer
        $texts = @($series[$j - 1].texts)
        if ($e.labels) {
            $one.HasDataLabels = $true
            for ($i = 1; $i -le $texts.Count; $i++) { $one.Points($i).DataLabel.Text = [string]$texts[$i - 1] }
            $one.DataLabels().Font.Size = $e.size - 1
        }
    }
    $colors = @($e.pointColors)
    for ($i = 1; $i -le $colors.Count; $i++) {
        if ($colors[$i - 1]) { Set-ThemeColor $chart.SeriesCollection(1).Points($i).Format.Fill.ForeColor $colors[$i - 1] }
    }
    $chart.ChartGroups(1).GapWidth = 55
    if ($e.reverse) { $chart.Axes(1).ReversePlotOrder = $true }
    $values = $chart.Axes(2)
    $values.MinimumScale = 0
    $values.MaximumScale = $e.max
    $values.HasMajorGridlines = $false
    $values.Delete()
}

$app = New-Object -ComObject PowerPoint.Application
# charts can only be added to a presentation that has a window; it is closed at the end
$pres = $app.Presentations.Add(-1)
try {
    $pres.PageSetup.SlideWidth = 960
    $pres.PageSetup.SlideHeight = 540
    $scheme = $pres.SlideMaster.Theme.ThemeColorScheme
    foreach ($color in $deck.theme.colors.PSObject.Properties) {
        $scheme.Colors($themeIndex[$color.Name]).RGB = (ConvertTo-Bgr $color.Value)
    }
    $fonts = $pres.SlideMaster.Theme.ThemeFontScheme
    $fonts.MajorFont.Item(1).Name = $deck.theme.head
    $fonts.MinorFont.Item(1).Name = $deck.theme.body

    $layouts = $pres.SlideMaster.CustomLayouts
    $layoutNames = "Title Slide", "Title and Content", "Section Header", "Two Content", "Comparison", "Title Only",
        "Blank", "Content with Caption", "Picture with Caption", "Title and Vertical Text", "Vertical Title and Text"
    for ($i = 1; $i -le $layouts.Count -and $i -le $layoutNames.Count; $i++) { $layouts.Item($i).Name = $layoutNames[$i - 1] }
    foreach ($shape in $layouts.Item(6).Shapes) {
        if ($shape.Type -eq 14 -and $shape.PlaceholderFormat.Type -eq 1) {
            $shape.Left = 40; $shape.Top = 18; $shape.Width = 764; $shape.Height = 62
            $shape.TextFrame.TextRange.Font.Size = 26
            Set-ThemeColor $shape.TextFrame.TextRange.Font.Color "dk2"
        }
    }

    $number = 0
    foreach ($s in $deck.slides) {
        $number++
        $isTitle = ($s.layout -eq "title")
        $layout = 6
        if ($isTitle) { $layout = 1 }
        $slide = $pres.Slides.AddSlide($number, $layouts.Item($layout))
        if ($s.dark) {
            $slide.FollowMasterBackground = 0
            $slide.Background.Fill.Solid()
            Set-ThemeColor $slide.Background.Fill.ForeColor "dk2"
        }
        $title = $slide.Shapes.Placeholders.Item(1)
        Set-RichText $title.TextFrame.TextRange $s.title
        if ($isTitle) {
            $title.Left = 60; $title.Top = 48; $title.Width = 840; $title.Height = 150
            $title.TextFrame.TextRange.Font.Size = 36
            $title.TextFrame.TextRange.ParagraphFormat.Alignment = 1
            $title.TextFrame.VerticalAnchor = 4
            $subtitle = $slide.Shapes.Placeholders.Item(2)
            $subtitle.Left = 60; $subtitle.Top = 214; $subtitle.Width = 840; $subtitle.Height = 80
            Set-RichText $subtitle.TextFrame.TextRange (@($s.subtitle) -join "`r")
            $subtitle.TextFrame.TextRange.Font.Size = 18
            $subtitle.TextFrame.TextRange.ParagraphFormat.Alignment = 1
            if ($s.dark) { Set-ThemeColor $subtitle.TextFrame.TextRange.Font.Color "lt2" }
        }
        if ($s.dark) { Set-ThemeColor $title.TextFrame.TextRange.Font.Color "lt1" }
        foreach ($e in $s.elements) {
            try {
                switch ($e.type) {
                    "text" { Add-Text $slide $e }
                    "box" { Add-Box $slide $e }
                    "arrow" { Add-Arrow $slide $e }
                    "image" { Add-Image $slide $e }
                    "table" { Add-Table $slide $e }
                    "chart" { Add-Chart $slide $e }
                    default { throw "unknown element $($e.type)" }
                }
            }
            catch {
                throw "slide $number, $($e.type), line $($_.InvocationInfo.ScriptLineNumber): $($_.Exception.Message)"
            }
        }
        if (-not $isTitle) { $slide.HeadersFooters.SlideNumber.Visible = -1 }
        $slide.NotesPage.Shapes.Placeholders.Item(2).TextFrame.TextRange.Text = $s.notes
    }
    foreach ($section in $deck.sections) { [void]$pres.SectionProperties.AddBeforeSlide($section.first, $section.name) }

    $pres.SaveAs($Out, 24)
    if ($Preview) {
        for ($i = 1; $i -le $pres.Slides.Count; $i++) {
            $pres.Slides.Item($i).Export((Join-Path $Preview ("slide{0:D2}.png" -f $i)), "PNG", 1600, 900)
        }
    }
    "$($pres.Slides.Count) slides written to $Out"
}
finally {
    $pres.Saved = -1
    $pres.Close()
    if ($app.Presentations.Count -eq 0) { $app.Quit() }   # never close presentations the user has open
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app)
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
