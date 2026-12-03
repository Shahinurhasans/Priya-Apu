Create an editable PDF from a folder of images and an Excel sheet.

Inputs:
- Image folder: [FOLDER PATH, e.g. F:\Priya Apu\BD_PHASE_2_Cleaned]
- Excel file: [EXCEL PATH, e.g.F:\Priya Apu\BD_PHASE_2_Cleaned\PHAGE_@_1to200.xlsx]
- Output PDF: [OUTPUT NAME, e.g. Image_Full_Set_Phase2.pdf], saved in the image folder

Excel format:
- Sheet 1, row 1 is the header: Image Name | ES | Status.
- One row per ES entry. An image can have several rows.
- Image names may be unpadded (1.jpg) or zero-padded (001.jpg). Match them by number to the files in the folder, and label each page with the actual file name.

Page layout (one image per page, A4 portrait):
- A thin grey border around the whole page.
- The image name in bold at the top, inside the border.
- The image centred below the name, scaled to fit without distortion. Resize large photos to about 1600 px, JPEG quality 80, to keep the file size down.
- Directly below the image, a table with two columns, "ES" and "Status", with a grey header row.
- Each table has at least 6 rows. If an image has more than 6 Excel rows, add rows until every entry fits.
- Fill the ES and Status cells from the Excel rows for that image. Leave unused rows empty.
- Each cell must be an editable PDF form text field, so it can be typed into in Acrobat, Foxit, or Chrome/Edge. Do not write the Excel values as plain text.

Scope:
- Include only the images that appear in the Excel sheet and exist in the folder.
- Order pages by image number, ascending.
- Report how many images were included, and list any sheet images with no file or any files with no sheet entry.

Do not change the Excel file or the images. Edits made in the PDF stay in the PDF.

When done, check page 1 and give me the path to the PDF.
